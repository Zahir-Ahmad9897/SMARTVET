package org.smartvet.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class ImageOpsTest {
    private fun gray(w: Int, h: Int, v: IntArray) = Rgb(w, h, IntArray(v.size) { (v[it] shl 16) or (v[it] shl 8) or v[it] })
    private fun red(a: Rgb) = IntArray(a.px.size) { a.ch(it, 0) }

    @Test fun pilBilinearShrinkByHand() {
        // Pillow: out0 = (0*3 + 70*3 + 140*1)/7 = 50, out1 = (70*1 + 140*3 + 210*3)/7 = 160
        val r = pilBilinear(gray(4, 1, intArrayOf(0, 70, 140, 210)), 2, 1)
        assertArrayEquals(intArrayOf(50, 160), red(r))
    }

    @Test fun pilBilinearSameSizeIsCopy() {
        val a = gray(3, 2, intArrayOf(1, 2, 3, 4, 5, 6))
        assertArrayEquals(a.px, pilBilinear(a, 3, 2).px)
    }

    @Test fun pilBilinearFlatStaysFlat() {
        val a = gray(37, 23, IntArray(37 * 23) { 123 })
        assert(red(pilBilinear(a, 11, 50)).all { it == 123 })
    }

    @Test fun cvLinearHalfIsAreaAverage() {
        val r = cvLinear(gray(2, 2, intArrayOf(10, 20, 30, 41)), 1, 1)
        assertArrayEquals(intArrayOf(25), red(r))                      // (10+20+30+41+2) >> 2
    }

    @Test fun cropBoxRuleSameAsPython() {
        assertNull(cropBox(emptyList(), 100, 100))
        assertNull(cropBox(listOf(doubleArrayOf(0.0, 0.0, 100.0, 100.0)), 100, 100))
        assertNull(cropBox(listOf(doubleArrayOf(10.0, 10.0, 30.0, 30.0)), 1000, 1000))
        val b = cropBox(listOf(doubleArrayOf(100.0, 100.0, 300.0, 400.0), doubleArrayOf(250.0, 150.0, 500.0, 450.0)), 1000, 1000)
        assertArrayEquals(intArrayOf(60, 65, 540, 485), b)
    }

    @Test fun phoneBoxAndViewsSameAsPython() {
        val boxes = arrayOf(floatArrayOf(100f, 100f, 200f, 200f), floatArrayOf(0f, 0f, 10f, 10f))
        val b = phoneBox(boxes, floatArrayOf(0.9f, 0.9f), longArrayOf(21, 1), setOf(21L), 640, 320)
        assertArrayEquals(intArrayOf(180, 90, 420, 210), b)
        assertNull(phoneBox(arrayOf(floatArrayOf(100f, 100f, 200f, 200f)), floatArrayOf(0.2f), longArrayOf(21), setOf(21L), 640, 320))
        val a = Rgb(640, 320, IntArray(640 * 320))
        val v = phoneViews(a, b)
        assertEquals(listOf(240 to 120, 640 to 320, 168 to 84), v.map { it.w to it.h })
        assertEquals(640, phoneViews(a, null)[0].w)
    }

    @Test fun limitSideRoundsLikePython() {
        val a = Rgb(2000, 1500, IntArray(2000 * 1500))
        val r = limitSide(a, 1024)
        assertEquals(1024 to 768, r.w to r.h)
    }

    @Test fun classifierInputShapeAndNormalise() {
        val a = gray(500, 400, IntArray(500 * 400) { 255 })
        val x = classifierInput(a, 384, floatArrayOf(0.5f, 0.5f, 0.5f), floatArrayOf(0.5f, 0.5f, 0.5f))
        assertEquals(3 * 384 * 384, x.size)
        assert(x.all { kotlin.math.abs(it - 1f) < 1e-6 })
    }
}
