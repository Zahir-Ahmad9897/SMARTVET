package org.smartvet.app

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min

/** RGB image, pixels 0xRRGGBB row by row. Pure Kotlin (no Android) so it is unit-tested on the JVM. */
class Rgb(val w: Int, val h: Int, val px: IntArray) {
    init { require(px.size == w * h) }
    fun ch(i: Int, c: Int) = (px[i] shr (16 - 8 * c)) and 255
}

private fun pack(r: Int, g: Int, b: Int) = (r shl 16) or (g shl 8) or b

/**
 * Same as Pillow Image.resize(..., Image.BILINEAR) for 8-bit RGB (Resample.c: triangle filter widened when
 * shrinking, 22-bit fixed-point coefficients, horizontal pass then vertical pass, uint8 between passes).
 */
fun pilBilinear(src: Rgb, w: Int, h: Int): Rgb {
    if (w == src.w && h == src.h) return Rgb(w, h, src.px.copyOf())
    val tmp = pilPass(src, w, true)
    return pilPass(tmp, h, false)
}

private const val PREC = 22

private class Coeffs(val bounds: IntArray, val k: IntArray, val ksize: Int)

private fun pilCoeffs(inSize: Int, outSize: Int): Coeffs {
    val scale = inSize.toDouble() / outSize
    val filterscale = max(scale, 1.0)
    val support = 1.0 * filterscale
    val ksize = ceil(support).toInt() * 2 + 1
    val bounds = IntArray(outSize * 2)
    val k = IntArray(outSize * ksize)
    val pre = DoubleArray(ksize)
    for (xx in 0 until outSize) {
        val center = (xx + 0.5) * scale
        val ss = 1.0 / filterscale
        var xmin = (center - support + 0.5).toInt(); if (xmin < 0) xmin = 0
        var xmax = (center + support + 0.5).toInt(); if (xmax > inSize) xmax = inSize
        xmax -= xmin
        var ww = 0.0
        for (x in 0 until xmax) {
            var t = (x + xmin - center + 0.5) * ss; if (t < 0) t = -t
            val wv = if (t < 1.0) 1.0 - t else 0.0
            pre[x] = wv; ww += wv
        }
        for (x in 0 until ksize) {
            val v = if (x < xmax && ww != 0.0) pre[x] / ww else 0.0
            k[xx * ksize + x] = if (v < 0) (-0.5 + v * (1 shl PREC)).toInt() else (0.5 + v * (1 shl PREC)).toInt()
        }
        bounds[2 * xx] = xmin; bounds[2 * xx + 1] = xmax
    }
    return Coeffs(bounds, k, ksize)
}

private fun clip8(v: Int): Int { val r = v shr PREC; return if (r < 0) 0 else if (r > 255) 255 else r }

private fun pilPass(src: Rgb, outSize: Int, horizontal: Boolean): Rgb {
    val inSize = if (horizontal) src.w else src.h
    if (outSize == inSize) return src
    val c = pilCoeffs(inSize, outSize)
    val ow = if (horizontal) outSize else src.w
    val oh = if (horizontal) src.h else outSize
    val out = IntArray(ow * oh)
    for (y in 0 until oh) for (x in 0 until ow) {
        val o = if (horizontal) x else y
        val xmin = c.bounds[2 * o]; val n = c.bounds[2 * o + 1]; val kb = o * c.ksize
        var r = 1 shl (PREC - 1); var g = r; var b = r
        for (i in 0 until n) {
            val p = if (horizontal) src.px[y * src.w + xmin + i] else src.px[(xmin + i) * src.w + x]
            val kv = c.k[kb + i]
            r += ((p shr 16) and 255) * kv; g += ((p shr 8) and 255) * kv; b += (p and 255) * kv
        }
        out[y * ow + x] = pack(clip8(r), clip8(g), clip8(b))
    }
    return Rgb(ow, oh, out)
}

/** cv2.resize(..., INTER_LINEAR) for uint8 (11-bit fixed point; exact 2x shrink uses INTER_AREA like OpenCV). */
fun cvLinear(src: Rgb, w: Int, h: Int): Rgb {
    if (w == src.w && h == src.h) return Rgb(w, h, src.px.copyOf())
    if (src.w == 2 * w && src.h == 2 * h) {
        val out = IntArray(w * h)
        for (y in 0 until h) for (x in 0 until w) {
            val i = 2 * y * src.w + 2 * x
            val q = intArrayOf(src.px[i], src.px[i + 1], src.px[i + src.w], src.px[i + src.w + 1])
            fun avg(sh: Int) = (q.sumOf { (it shr sh) and 255 } + 2) shr 2
            out[y * w + x] = pack(avg(16), avg(8), avg(0))
        }
        return Rgb(w, h, out)
    }
    fun table(inSize: Int, outSize: Int): Pair<IntArray, IntArray> {
        val scale = inSize.toDouble() / outSize
        val s0 = IntArray(outSize); val a = IntArray(outSize)
        for (d in 0 until outSize) {
            var f = ((d + 0.5) * scale - 0.5).toFloat()
            var s = floor(f).toInt(); f -= s
            if (s < 0) { f = 0f; s = 0 }
            if (s >= inSize - 1) { f = 0f; s = inSize - 1 }
            s0[d] = s; a[d] = Math.round((1f - f) * 2048f)
        }
        return s0 to a
    }
    val (sx, ax) = table(src.w, w); val (sy, ay) = table(src.h, h)
    val out = IntArray(w * h)
    for (y in 0 until h) {
        val y0 = sy[y]; val y1 = min(y0 + 1, src.h - 1); val b0 = ay[y]; val b1 = 2048 - b0
        for (x in 0 until w) {
            val x0 = sx[x]; val x1 = min(x0 + 1, src.w - 1); val a0 = ax[x]; val a1 = 2048 - a0
            var p = 0
            for (sh in intArrayOf(16, 8, 0)) {
                fun v(xx: Int, yy: Int) = (src.px[yy * src.w + xx] shr sh) and 255
                val r0 = v(x0, y0) * a0 + v(x1, y0) * a1
                val r1 = v(x0, y1) * a0 + v(x1, y1) * a1
                val r = (b0.toLong() * r0 + b1.toLong() * r1 + (1L shl 21)) shr 22
                p = p or (r.toInt().coerceIn(0, 255) shl sh)
            }
            out[y * w + x] = p
        }
    }
    return Rgb(w, h, out)
}

/** Python phone_load step 2: long side <= maxSide, Pillow bilinear, size = round-half-even like Python round(). */
fun limitSide(a: Rgb, maxSide: Int): Rgb {
    val s = min(1.0, maxSide.toDouble() / max(a.w, a.h))
    if (s >= 1.0) return a
    return pilBilinear(a, Math.rint(a.w * s).toInt(), Math.rint(a.h * s).toInt())
}

fun crop(a: Rgb, box: IntArray): Rgb {
    val (x0, y0, x1, y1) = box.toList()
    val w = x1 - x0; val h = y1 - y0
    val out = IntArray(w * h)
    for (y in 0 until h) System.arraycopy(a.px, (y0 + y) * a.w + x0, out, y * w, w)
    return Rgb(w, h, out)
}

/** Python crop_box: union of boxes + pad; null if no box, too small, or almost the whole photo. */
fun cropBox(boxes: List<DoubleArray>, w: Int, h: Int, pad: Double = 0.10, minSide: Int = 64, maxArea: Double = 0.9): IntArray? {
    if (boxes.isEmpty()) return null
    var x0 = boxes.minOf { it[0] }; var y0 = boxes.minOf { it[1] }; var x1 = boxes.maxOf { it[2] }; var y1 = boxes.maxOf { it[3] }
    val dx = (x1 - x0) * pad; val dy = (y1 - y0) * pad
    val a = max(0.0, x0 - dx).toInt(); val b = max(0.0, y0 - dy).toInt()
    val c = min(w.toDouble(), x1 + dx).toInt(); val d = min(h.toDouble(), y1 + dy).toInt()
    return if ((c - a).toLong() * (d - b) < maxArea * w * h && min(c - a, d - b) >= minSide) intArrayOf(a, b, c, d) else null
}

/** Python phone_box: keep animal boxes with score >= minScore, scale from px x px to the photo, then cropBox. */
fun phoneBox(boxes: Array<FloatArray>, scores: FloatArray, labels: LongArray, ids: Set<Long>, w: Int, h: Int,
             px: Int = 320, minScore: Double = 0.3): IntArray? {
    val keep = ArrayList<DoubleArray>()
    val fx = w.toDouble() / px; val fy = h.toDouble() / px
    for (i in scores.indices) if (labels[i] in ids && scores[i] >= minScore) {
        val b = boxes[i]; keep.add(doubleArrayOf(b[0] * fx, b[1] * fy, b[2] * fx, b[3] * fy))
    }
    return cropBox(keep, w, h)
}

/** Python phone_views: crop (whole photo if no box), whole photo, centre zoom of the crop. */
fun phoneViews(a: Rgb, box: IntArray?, zoom: Double = 0.7): List<Rgb> {
    val c = if (box != null) crop(a, box) else a
    val zw = (c.w * zoom).toInt(); val zh = (c.h * zoom).toInt()
    val x0 = (c.w - zw) / 2; val y0 = (c.h - zh) / 2
    return listOf(c, a, crop(c, intArrayOf(x0, y0, x0 + zw, y0 + zh)))
}

/** Detector input: cv2 bilinear to px x px, /255, CHW. */
fun detInput(a: Rgb, px: Int = 320): FloatArray {
    val r = cvLinear(a, px, px); val n = px * px
    val out = FloatArray(3 * n)
    for (c in 0 until 3) for (i in 0 until n) out[c * n + i] = r.ch(i, c) / 255f
    return out
}

/** torchvision Resize(px) (short side, PIL bilinear) + CenterCrop(px) + ToTensor + Normalize, CHW. */
fun classifierInput(v: Rgb, px: Int, mean: FloatArray, std: FloatArray): FloatArray {
    val short = min(v.w, v.h); val long = max(v.w, v.h)
    val nl = (px.toDouble() * long / short).toInt()          // Python int(size * long / short)
    val r = if (v.w <= v.h) pilBilinear(v, px, nl) else pilBilinear(v, nl, px)
    val top = Math.rint((r.h - px) / 2.0).toInt(); val left = Math.rint((r.w - px) / 2.0).toInt()
    val c = crop(r, intArrayOf(left, top, left + px, top + px)); val n = px * px
    val out = FloatArray(3 * n)
    for (ch in 0 until 3) for (i in 0 until n) out[ch * n + i] = (c.ch(i, ch) / 255f - mean[ch]) / std[ch]
    return out
}
