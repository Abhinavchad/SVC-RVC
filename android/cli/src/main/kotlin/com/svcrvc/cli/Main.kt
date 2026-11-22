package com.svcrvc.cli

import com.svcrvc.core.RvcEngine
import com.svcrvc.core.RvcOptions
import com.svcrvc.core.WavIO
import java.io.File
import kotlin.system.exitProcess

/**
 * Runs the same Kotlin pipeline as the Android app on a PC, to check it against scripts/onnx_infer.py.
 *
 *   gradlew :cli:run --args="--models exports/int8 --voice singerA --input test_inputs --output outputs/kotlin_int8 --auto-pitch"
 *   gradlew :cli:run --args="--models exports/int8 --input test_inputs/tenor1.wav --output outputs/t.wav --pitch 12"
 * (paths are relative to the repo root)
 */
fun main(args: Array<String>) {
    val a = args.toList()
    fun opt(name: String, def: String? = null): String? = a.indexOf(name).let { if (it >= 0 && it + 1 < a.size) a[it + 1] else def }
    val models = File(opt("--models", "exports/int8")!!)
    val voice = opt("--voice") ?: RvcEngine.listVoices(models).firstOrNull()
        ?: run { System.err.println("no <voice>_gen.onnx in $models"); exitProcess(1) }
    val input = File(opt("--input") ?: run { System.err.println("--input required"); exitProcess(1) })
    val output = File(opt("--output") ?: run { System.err.println("--output required"); exitProcess(1) })
    val pitch = opt("--pitch", "0")!!.toInt()
    val autoPitch = "--auto-pitch" in a
    val threads = opt("--threads", "0")!!.toInt()

    val jobs = if (input.isDirectory) {
        input.listFiles { f -> f.extension.equals("wav", true) }!!.sortedBy { it.name }.map { it to File(output, it.name) }
    } else listOf(input to output)

    RvcEngine(models, voice, RvcOptions(threads = threads)).use { engine ->
        println("voice=$voice  models=$models  loaded in %.1fs  output %d Hz".format(engine.loadSeconds, engine.targetSampleRate))
        var audioSec = 0.0
        var procSec = 0.0
        for ((inp, out) in jobs) {
            val semis = if (autoPitch) (if (inp.name.startsWith("tenor")) 12 else 0) else pitch
            val audio = inp.inputStream().use { WavIO.read(it) }
            val x = RvcEngine.prepareInput(audio)
            val r = engine.convert(x, semis)
            out.parentFile?.mkdirs()
            out.outputStream().use { WavIO.writePcm16(it, r.pcm16, r.sampleRate) }
            audioSec += r.inputSeconds
            procSec += r.timings.total
            println("%s: %.1fs audio in %.2fs (RTF %.2f) | hubert %.2fs fcpe %.2fs gen %.2fs -> %s".format(
                inp.name, r.inputSeconds, r.timings.total, r.rtf, r.timings.hubert, r.timings.fcpe, r.timings.generator, out))
        }
        println("total RTF %.2f".format(procSec / audioSec))
    }
}
