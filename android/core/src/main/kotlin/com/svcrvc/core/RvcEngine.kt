package com.svcrvc.core

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Random
import kotlin.math.abs
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/** Tunables. Defaults = RVC's CPU settings (configs/config.py: x_pad=1, x_query=6, x_center=38, x_max=41). */
data class RvcOptions(
    val threads: Int = 0,                 // ONNX Runtime intra-op threads, 0 = library default
    val useXnnpack: Boolean = false,      // Android: XNNPACK execution provider for float ops
    val xPad: Int = 1,
    val xQuery: Int = 6,
    val xCenter: Int = 38,                // long audio is cut near every xCenter seconds (at a quiet spot)
    val xMax: Int = 41,
    val protect: Float = 0.33f,           // keep consonants/breaths from the input (0.5 = off)
    val seed: Long = 0,
)

/** Wall-clock seconds spent in each model, for benchmarking. */
data class RvcTimings(var hubert: Double = 0.0, var fcpe: Double = 0.0, var generator: Double = 0.0, var total: Double = 0.0)

data class RvcResult(val pcm16: ShortArray, val sampleRate: Int, val timings: RvcTimings, val inputSeconds: Double) {
    val rtf: Double get() = timings.total / inputSeconds
}

/**
 * RVC v2 singing-voice conversion with three ONNX graphs (see scripts/export_onnx.py):
 *   hubert_base.onnx, fcpe.onnx, <voice>_gen.onnx (+ optional <voice>_gen.json with the sample rate).
 * A 1:1 port of scripts/onnx_infer.py, which itself mirrors RVC/infer/vc/pipeline.py.
 * Feature-index retrieval is not done on device (index_rate = 0).
 */
class RvcEngine(modelDir: File, voice: String, private val opt: RvcOptions = RvcOptions()) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val hubert: OrtSession
    private val fcpe: OrtSession
    private val gen: OrtSession
    val targetSampleRate: Int
    val loadSeconds: Double

    init {
        val t0 = System.nanoTime()
        val so = OrtSession.SessionOptions().apply {
            if (opt.threads > 0) setIntraOpNumThreads(opt.threads)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            if (opt.useXnnpack) {
                try {
                    addXnnpack(mapOf("intra_op_num_threads" to (if (opt.threads > 0) opt.threads else 4).toString()))
                } catch (e: Throwable) { /* not available in this ONNX Runtime build: stay on CPU EP */ }
            }
        }
        fun f(name: String) = File(modelDir, name).also { require(it.isFile) { "missing model file: $it" } }
        hubert = env.createSession(f("hubert_base.onnx").path, so)
        fcpe = env.createSession(f("fcpe.onnx").path, so)
        gen = env.createSession(f("${voice}_gen.onnx").path, so)
        val meta = File(modelDir, "${voice}_gen.json")
        targetSampleRate = if (meta.isFile) {
            Regex("\"sample_rate\"\\s*:\\s*(\\d+)").find(meta.readText())?.groupValues?.get(1)?.toInt() ?: 40000
        } else 40000
        loadSeconds = (System.nanoTime() - t0) / 1e9
    }

    companion object {
        const val SR_IN = 16000
        const val WINDOW = 160
        private const val F0_MIN = 50.0
        private const val F0_MAX = 1100.0

        /** Voices available in a model folder = files named <voice>_gen.onnx. */
        fun listVoices(modelDir: File): List<String> =
            modelDir.listFiles { f -> f.name.endsWith("_gen.onnx") }?.map { it.name.removeSuffix("_gen.onnx") }?.sorted()
                ?: emptyList()

        /** Load any decoded audio into the 16 kHz mono float signal RVC expects. */
        fun prepareInput(audio: Audio): FloatArray {
            val x = Dsp.resample(audio.samples, audio.sampleRate, SR_IN)
            Dsp.preNormalize(x)
            return x
        }
    }

    private fun secondsSince(t0: Long) = (System.nanoTime() - t0) / 1e9

    // ------------------------------------------------------------------------------------------------
    /** f0 for the whole padded signal -> (coarse pitch 1..255, f0 in Hz after the semitone shift). */
    private fun getF0(x: FloatArray, semitones: Int, t: RvcTimings): Pair<LongArray, FloatArray> {
        val t0 = System.nanoTime()
        val f0f = OnnxTensor.createTensor(env, FloatBuffer.wrap(x), longArrayOf(1, x.size.toLong())).use { inp ->
            fcpe.run(mapOf("wav16k" to inp)).use { res -> (res[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also { b.get(it) } } }
        }
        t.fcpe += secondsSince(t0)
        val f0 = DoubleArray(f0f.size) { f0f[it].toDouble() }
        // np.interp over unvoiced frames (edges take the nearest voiced value)
        val voiced = f0.indices.filter { f0[it] != 0.0 }
        if (voiced.isNotEmpty() && voiced.size < f0.size) {
            var vi = 0
            for (i in f0.indices) {
                if (f0[i] != 0.0) continue
                while (vi < voiced.size - 1 && voiced[vi + 1] < i) vi++
                f0[i] = when {
                    i <= voiced.first() -> f0[voiced.first()]
                    i >= voiced.last() -> f0[voiced.last()]
                    else -> {
                        val a = voiced[vi]; val b = voiced[vi + 1]
                        f0[a] + (f0[b] - f0[a]) * (i - a).toDouble() / (b - a)
                    }
                }
            }
        }
        val shift = 2.0.pow(semitones / 12.0)
        val melMin = 1127 * ln(1 + F0_MIN / 700)
        val melMax = 1127 * ln(1 + F0_MAX / 700)
        val pitchf = FloatArray(f0.size)
        val pitch = LongArray(f0.size)
        for (i in f0.indices) {
            val hz = f0[i] * shift
            pitchf[i] = hz.toFloat()
            var mel = 1127 * ln(1 + hz / 700)
            if (mel > 0) mel = (mel - melMin) * 254 / (melMax - melMin) + 1
            if (mel <= 1) mel = 1.0
            if (mel > 255) mel = 255.0
            pitch[i] = Math.rint(mel).toLong()
        }
        return pitch to pitchf
    }

    // ------------------------------------------------------------------------------------------------
    /** One chunk: HuBERT -> (protect) -> generator. Returns audio at targetSampleRate. */
    private fun vc(chunk: FloatArray, pitchIn: LongArray, pitchfIn: FloatArray, rng: Random, t: RvcTimings): FloatArray {
        val t0 = System.nanoTime()
        val (feats, frames) = OnnxTensor.createTensor(env, FloatBuffer.wrap(chunk), longArrayOf(1, chunk.size.toLong())).use { inp ->
            hubert.run(mapOf("wav16k" to inp)).use { res ->
                val tt = res[0] as OnnxTensor
                val shape = tt.info.shape
                val b = tt.floatBuffer
                FloatArray(b.remaining()).also { b.get(it) } to shape[1].toInt()
            }
        }
        t.hubert += secondsSince(t0)

        var pLen = chunk.size / WINDOW
        if (frames * 2 < pLen) pLen = frames * 2
        pLen = min(pLen, min(pitchIn.size, pitchfIn.size))
        val dim = 768
        // nearest x2 upsampling in time (F.interpolate scale_factor=2) + protect blend with the same features
        // (no index on device, so feats0 == feats and the protect blend is an identity; kept for clarity)
        val phone = FloatArray(pLen * dim)
        for (i in 0 until pLen) System.arraycopy(feats, (i / 2) * dim, phone, i * dim, dim)

        val rnd = FloatArray(192 * pLen) { rng.nextGaussian().toFloat() }
        val t1 = System.nanoTime()
        val out = OnnxTensor.createTensor(env, FloatBuffer.wrap(phone), longArrayOf(1, pLen.toLong(), dim.toLong())).use { tPhone ->
            OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(pLen.toLong())), longArrayOf(1)).use { tLen ->
                OnnxTensor.createTensor(env, LongBuffer.wrap(pitchIn.copyOf(pLen)), longArrayOf(1, pLen.toLong())).use { tPitch ->
                    OnnxTensor.createTensor(env, FloatBuffer.wrap(pitchfIn.copyOf(pLen)), longArrayOf(1, pLen.toLong())).use { tPitchf ->
                        OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(0)), longArrayOf(1)).use { tSid ->
                            OnnxTensor.createTensor(env, FloatBuffer.wrap(rnd), longArrayOf(1, 192, pLen.toLong())).use { tRnd ->
                                gen.run(mapOf("phone" to tPhone, "phone_lengths" to tLen, "pitch" to tPitch,
                                    "pitchf" to tPitchf, "sid" to tSid, "rnd" to tRnd)).use { res ->
                                    val b = (res[0] as OnnxTensor).floatBuffer
                                    FloatArray(b.remaining()).also { b.get(it) }
                                }
                            }
                        }
                    }
                }
            }
        }
        t.generator += secondsSince(t1)
        return out
    }

    // ------------------------------------------------------------------------------------------------
    /**
     * Convert a 16 kHz mono signal (see [prepareInput]). [semitones] shifts the pitch (+12 male -> female).
     * [progress] gets (done chunks, total chunks).
     */
    fun convert(input16k: FloatArray, semitones: Int, progress: (Int, Int) -> Unit = { _, _ -> }): RvcResult {
        val tStart = System.nanoTime()
        val t = RvcTimings()
        val rng = Random(opt.seed)
        val tPad = SR_IN * opt.xPad
        val tPadTgt = targetSampleRate * opt.xPad
        val tPad2 = tPad * 2
        val tQuery = SR_IN * opt.xQuery
        val tCenter = SR_IN * opt.xCenter
        val tMax = SR_IN * opt.xMax

        val audio = Dsp.highPassFiltFilt(input16k)
        val n = audio.size

        // cut points: quietest spot within +-xQuery s of every xCenter s (only for long audio)
        val optTs = ArrayList<Int>()
        val audioPad1 = Dsp.reflectPad(audio, WINDOW / 2, WINDOW / 2)
        if (audioPad1.size > tMax) {
            val sum = FloatArray(n)
            for (i in 0 until WINDOW) for (j in 0 until n) sum[j] += abs(audioPad1[i + j])
            var c = tCenter
            while (c < n) {
                val lo = c - tQuery
                val hi = min(c + tQuery, n)
                var best = lo
                for (j in lo until hi) if (sum[j] < sum[best]) best = j
                optTs.add(best)
                c += tCenter
            }
        }

        val audioPad = Dsp.reflectPad(audio, tPad, tPad)
        val pLenAll = audioPad.size / WINDOW
        val (pitchAll, pitchfAll) = getF0(audioPad, semitones, t)
        val pitch = pitchAll.copyOf(min(pLenAll, pitchAll.size))
        val pitchf = pitchfAll.copyOf(min(pLenAll, pitchfAll.size))

        val pieces = ArrayList<FloatArray>()
        val total = optTs.size + 1
        var s = 0
        var last: Int? = null
        for ((k, tt0) in optTs.withIndex()) {
            val tt = tt0 / WINDOW * WINDOW
            val chunk = audioPad.copyOfRange(s, min(tt + tPad2 + WINDOW, audioPad.size))
            val y = vc(chunk, pitch.copyOfRange(s / WINDOW, min((tt + tPad2) / WINDOW, pitch.size)),
                pitchf.copyOfRange(s / WINDOW, min((tt + tPad2) / WINDOW, pitchf.size)), rng, t)
            pieces.add(y.copyOfRange(tPadTgt, max(tPadTgt, y.size - tPadTgt)))
            s = tt
            last = tt
            progress(k + 1, total)
        }
        val start = last ?: 0
        val y = vc(audioPad.copyOfRange(start, audioPad.size), pitch.copyOfRange(start / WINDOW, pitch.size),
            pitchf.copyOfRange(start / WINDOW, pitchf.size), rng, t)
        pieces.add(y.copyOfRange(tPadTgt, max(tPadTgt, y.size - tPadTgt)))
        progress(total, total)

        val outLen = pieces.sumOf { it.size }
        val outF = FloatArray(outLen)
        var o = 0
        for (p in pieces) { System.arraycopy(p, 0, outF, o, p.size); o += p.size }
        var peak = 0f
        for (v in outF) peak = max(peak, abs(v))
        val p99 = peak / 0.99f
        val scale = if (p99 > 1f) 32768.0 / p99 else 32768.0
        val pcm = ShortArray(outLen) { i ->
            val v = (outF[i] * scale).toLong()      // numpy astype(int16) truncates toward zero
            v.coerceIn(-32768, 32767).toInt().toShort()
        }
        t.total = secondsSince(tStart)
        return RvcResult(pcm, targetSampleRate, t, input16k.size.toDouble() / SR_IN)
    }

    override fun close() {
        gen.close(); fcpe.close(); hubert.close()
    }
}
