package com.svcrvc.core

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin
import kotlin.math.sqrt

/** Small signal-processing helpers, each a 1:1 port of what scripts/onnx_infer.py (numpy/scipy) does. */
object Dsp {

    // scipy.signal.butter(N=5, Wn=48, btype="high", fs=16000)  (RVC's 48 Hz high-pass)
    private val HP_B = doubleArrayOf(
        0.9699606451838447, -4.849803225919223, 9.699606451838447,
        -9.699606451838447, 4.849803225919223, -0.9699606451838447,
    )
    private val HP_A = doubleArrayOf(
        1.0, -4.939001819168364, 9.757863526739543,
        -9.639544849413458, 4.761506797356209, -0.9408236532054606,
    )
    // scipy.signal.lfilter_zi(b, a)
    private val HP_ZI = doubleArrayOf(
        -0.9699605304939276, 3.8798421289715876, -5.819763203738301,
        3.879842142541546, -0.9699605372808581,
    )

    /** scipy.signal.filtfilt(b, a, x) with defaults: padtype="odd", padlen=3*max(len(a),len(b)). */
    fun highPassFiltFilt(x: FloatArray): FloatArray = filtfilt(HP_B, HP_A, HP_ZI, x)

    fun filtfilt(b: DoubleArray, a: DoubleArray, zi: DoubleArray, xIn: FloatArray): FloatArray {
        val n = xIn.size
        val padlen = 3 * max(a.size, b.size)
        require(n > padlen) { "input too short for filtfilt ($n samples)" }
        // odd extension: 2*x[0] - x[padlen..1], x, 2*x[-1] - x[-2..-padlen-1]
        val ext = DoubleArray(n + 2 * padlen)
        val x0 = xIn[0].toDouble()
        val xn = xIn[n - 1].toDouble()
        for (i in 0 until padlen) ext[i] = 2 * x0 - xIn[padlen - i]
        for (i in 0 until n) ext[padlen + i] = xIn[i].toDouble()
        for (i in 0 until padlen) ext[padlen + n + i] = 2 * xn - xIn[n - 2 - i]

        val y = lfilter(b, a, ext, DoubleArray(zi.size) { zi[it] * ext[0] })
        y.reverse()
        val y2 = lfilter(b, a, y, DoubleArray(zi.size) { zi[it] * y[0] })
        y2.reverse()
        return FloatArray(n) { y2[padlen + it].toFloat() }
    }

    /** Direct-form II transposed IIR filter (scipy.signal.lfilter), a[0] == 1. */
    fun lfilter(b: DoubleArray, a: DoubleArray, x: DoubleArray, zi: DoubleArray): DoubleArray {
        val order = max(a.size, b.size) - 1
        val z = zi.copyOf(order)
        val y = DoubleArray(x.size)
        for (i in x.indices) {
            val xi = x[i]
            val yi = b[0] * xi + z[0]
            for (k in 1 until order) z[k - 1] = b[k] * xi + z[k] - a[k] * yi
            z[order - 1] = b[order] * xi - a[order] * yi
            y[i] = yi
        }
        return y
    }

    /** numpy.pad(x, (left, right), mode="reflect") - also for pads longer than the signal. */
    fun reflectPad(x: FloatArray, left: Int, right: Int): FloatArray {
        val n = x.size
        val out = FloatArray(n + left + right)
        val period = 2 * (n - 1)
        for (i in out.indices) {
            var j = i - left
            if (n == 1) { out[i] = x[0]; continue }
            j = Math.floorMod(j, period)
            if (j >= n) j = period - j
            out[i] = x[j]
        }
        return out
    }

    /** Peak-normalise like RVC's vc_single: if max|x| > 0.95, scale so that it is 0.95. */
    fun preNormalize(x: FloatArray) {
        var peak = 0f
        for (v in x) peak = max(peak, abs(v))
        val p = peak / 0.95f
        if (p > 1f) for (i in x.indices) x[i] /= p
    }

    /**
     * Band-limited windowed-sinc resampler (Kaiser window, 32 zero-crossings each side).
     * Python uses librosa/soxr; results differ by inaudible amounts (checked with eval_compare.py).
     */
    fun resample(x: FloatArray, srIn: Int, srOut: Int): FloatArray {
        if (srIn == srOut) return x.copyOf()
        val ratio = srOut.toDouble() / srIn
        val outLen = ((x.size * ratio)).toLong().toInt()
        val cutoff = 0.945 * min(1.0, ratio)            // relative to input Nyquist
        val zeros = 32
        val halfWidth = zeros / cutoff                   // in input samples
        val beta = 8.6
        val i0Beta = besselI0(beta)
        val out = FloatArray(outLen)
        for (o in 0 until outLen) {
            val t = o / ratio                            // position in input samples
            val first = kotlin.math.ceil(t - halfWidth).toInt()
            val last = kotlin.math.floor(t + halfWidth).toInt()
            var acc = 0.0
            var wsum = 0.0
            for (k in max(first, 0)..min(last, x.size - 1)) {
                val d = k - t
                val u = d / halfWidth
                if (u <= -1.0 || u >= 1.0) continue
                val win = besselI0(beta * sqrt(1 - u * u)) / i0Beta
                val arg = PI * d * cutoff
                val sinc = if (abs(arg) < 1e-9) 1.0 else sin(arg) / arg
                val w = cutoff * sinc * win
                acc += x[k] * w
                wsum += w
            }
            out[o] = acc.toFloat()
        }
        return out
    }

    private fun besselI0(x: Double): Double {
        var sum = 1.0
        var term = 1.0
        val q = x * x / 4
        var k = 1
        while (term > 1e-12 * sum) {
            term *= q / (k.toDouble() * k)
            sum += term
            k++
        }
        return sum
    }
}
