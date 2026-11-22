package com.svcrvc.core

import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.io.OutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Decoded audio: mono float samples in [-1, 1]. */
class Audio(val samples: FloatArray, val sampleRate: Int) {
    val seconds: Double get() = samples.size.toDouble() / sampleRate
}

/** Minimal RIFF/WAVE reader & writer (PCM 8/16/24/32-bit and IEEE float 32/64), mixes to mono. */
object WavIO {

    fun read(input: InputStream): Audio {
        val bytes = input.readBytes()
        val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        require(bytes.size >= 12 && String(bytes, 0, 4) == "RIFF" && String(bytes, 8, 4) == "WAVE") {
            "not a RIFF/WAVE file"
        }
        var pos = 12
        var format = -1
        var channels = 0
        var sampleRate = 0
        var bits = 0
        var dataOff = -1
        var dataLen = 0
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4)
            val len = bb.getInt(pos + 4)
            val body = pos + 8
            when (id) {
                "fmt " -> {
                    format = bb.getShort(body).toInt() and 0xffff
                    channels = bb.getShort(body + 2).toInt()
                    sampleRate = bb.getInt(body + 4)
                    bits = bb.getShort(body + 14).toInt()
                    if (format == 0xFFFE && len >= 26) format = bb.getShort(body + 24).toInt() and 0xffff
                }
                "data" -> {
                    dataOff = body
                    dataLen = minOf(len.toLong() and 0xffffffffL, (bytes.size - body).toLong()).toInt()
                }
            }
            if (dataOff >= 0 && format >= 0) break
            pos = body + len + (len and 1)
        }
        require(format == 1 || format == 3) { "unsupported WAV format tag $format" }
        require(dataOff >= 0 && channels > 0) { "WAV has no data chunk" }
        val bps = bits / 8
        val frames = dataLen / (bps * channels)
        val out = FloatArray(frames)
        for (f in 0 until frames) {
            var acc = 0.0
            for (c in 0 until channels) {
                val p = dataOff + (f * channels + c) * bps
                acc += when {
                    format == 3 && bits == 32 -> bb.getFloat(p).toDouble()
                    format == 3 && bits == 64 -> bb.getDouble(p)
                    bits == 8 -> ((bytes[p].toInt() and 0xff) - 128) / 128.0
                    bits == 16 -> bb.getShort(p) / 32768.0
                    bits == 24 -> {
                        val v = (bytes[p].toInt() and 0xff) or ((bytes[p + 1].toInt() and 0xff) shl 8) or
                            (bytes[p + 2].toInt() shl 16)
                        v / 8388608.0
                    }
                    bits == 32 -> bb.getInt(p) / 2147483648.0
                    else -> error("unsupported bit depth $bits")
                }
            }
            out[f] = (acc / channels).toFloat()
        }
        return Audio(out, sampleRate)
    }

    fun writePcm16(out: OutputStream, samples: ShortArray, sampleRate: Int) {
        val dataLen = samples.size * 2
        val bb = ByteBuffer.allocate(44 + dataLen).order(ByteOrder.LITTLE_ENDIAN)
        bb.put("RIFF".toByteArray()).putInt(36 + dataLen).put("WAVE".toByteArray())
        bb.put("fmt ".toByteArray()).putInt(16).putShort(1).putShort(1).putInt(sampleRate)
            .putInt(sampleRate * 2).putShort(2).putShort(16)
        bb.put("data".toByteArray()).putInt(dataLen)
        for (s in samples) bb.putShort(s)
        out.write(bb.array())
        out.flush()
    }

    fun toBytesPcm16(samples: ShortArray, sampleRate: Int): ByteArray =
        ByteArrayOutputStream().also { writePcm16(it, samples, sampleRate) }.toByteArray()
}
