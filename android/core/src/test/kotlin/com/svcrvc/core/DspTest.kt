package com.svcrvc.core

import kotlin.math.abs
import kotlin.math.max
import kotlin.math.sin
import kotlin.test.Test
import kotlin.test.assertEquals
import kotlin.test.assertTrue

class DspTest {
    @Test
    fun filtfiltMatchesScipy() {
        val y = Dsp.highPassFiltFilt(DspFixtures.x)
        var err = 0f
        for (i in y.indices) err = max(err, abs(y[i] - DspFixtures.filtfilt[i]))
        assertTrue(err < 1e-5f, "max error $err")
    }

    @Test
    fun reflectPadMatchesNumpy() {
        val y = Dsp.reflectPad(DspFixtures.x.copyOf(5), 7, 9)
        assertEquals(DspFixtures.reflect.toList(), y.toList())
    }

    @Test
    fun resampleKeepsAToneAndLength() {
        val sr = 44100
        val x = FloatArray(sr) { (0.5 * sin(2 * Math.PI * 440 * it / sr)).toFloat() }
        val y = Dsp.resample(x, sr, 16000)
        assertEquals(16000, y.size)
        var err = 0.0
        for (i in 200 until y.size - 200) err = max(err, abs(y[i] - 0.5 * sin(2 * Math.PI * 440 * i / 16000.0)))
        assertTrue(err < 2e-3, "max error $err")
    }
}
