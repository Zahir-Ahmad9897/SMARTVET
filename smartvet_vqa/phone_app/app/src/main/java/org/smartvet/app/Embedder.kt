package org.smartvet.app

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.LongBuffer
import java.text.Normalizer
import kotlin.math.sqrt

/** BERT uncased WordPiece tokenizer (same rules as HF BertTokenizer: lowercase, strip accents, split punctuation). */
class WordPiece(vocab: List<String>, private val maxLen: Int = 128) {
    private val ids: Map<String, Int> = vocab.withIndex().associate { it.value to it.index }
    private val cls = ids.getValue("[CLS]"); private val sep = ids.getValue("[SEP]"); private val unk = ids.getValue("[UNK]")

    private fun isPunct(c: Char): Boolean {
        val i = c.code
        if (i in 33..47 || i in 58..64 || i in 91..96 || i in 123..126) return true
        return Character.getType(c).let {
            it == Character.CONNECTOR_PUNCTUATION.toInt() || it == Character.DASH_PUNCTUATION.toInt() || it == Character.START_PUNCTUATION.toInt() ||
            it == Character.END_PUNCTUATION.toInt() || it == Character.INITIAL_QUOTE_PUNCTUATION.toInt() ||
            it == Character.FINAL_QUOTE_PUNCTUATION.toInt() || it == Character.OTHER_PUNCTUATION.toInt()
        }
    }

    fun basic(text: String): List<String> {
        val t = Normalizer.normalize(text.lowercase(), Normalizer.Form.NFD).filter { Character.getType(it) != Character.NON_SPACING_MARK.toInt() }
        val out = ArrayList<String>(); val cur = StringBuilder()
        fun flush() { if (cur.isNotEmpty()) { out.add(cur.toString()); cur.clear() } }
        for (c in t) when {
            c.isWhitespace() -> flush()
            c.code == 0 || c.code == 0xFFFD || Character.isISOControl(c) -> {}
            isPunct(c) -> { flush(); out.add(c.toString()) }
            else -> cur.append(c)
        }
        flush()
        return out
    }

    fun wordPiece(word: String): List<Int> {
        if (word.length > 100) return listOf(unk)
        val out = ArrayList<Int>(); var start = 0
        while (start < word.length) {
            var end = word.length; var id: Int? = null
            while (start < end) {
                val sub = (if (start > 0) "##" else "") + word.substring(start, end)
                id = ids[sub]; if (id != null) break
                end--
            }
            if (id == null) return listOf(unk)
            out.add(id); start = end
        }
        return out
    }

    /** [CLS] tokens [SEP], cut to maxLen. */
    fun encode(text: String): IntArray {
        val body = basic(text).flatMap { wordPiece(it) }.take(maxLen - 2)
        return (listOf(cls) + body + listOf(sep)).toIntArray()
    }
}

/** all-MiniLM-L6-v2 (int8 ONNX, bundled by CI) -> 384-d unit vector (mean pooling). */
class Embedder(modelBytes: ByteArray, vocab: List<String>) : AutoCloseable {
    private val env = OrtEnvironment.getEnvironment()
    private val sess = env.createSession(modelBytes, OrtSession.SessionOptions().apply { setIntraOpNumThreads(2) })
    val tok = WordPiece(vocab)

    fun embed(text: String): FloatArray {
        val ids = tok.encode(text); val n = ids.size.toLong()
        val feeds = LinkedHashMap<String, OnnxTensor>()
        fun t(v: LongArray) = OnnxTensor.createTensor(env, LongBuffer.wrap(v), longArrayOf(1, n))
        for (name in sess.inputNames) feeds[name] = when (name) {
            "input_ids" -> t(LongArray(ids.size) { ids[it].toLong() })
            "attention_mask" -> t(LongArray(ids.size) { 1L })
            else -> t(LongArray(ids.size))                         // token_type_ids
        }
        try {
            sess.run(feeds).use { r ->
                @Suppress("UNCHECKED_CAST") val h = (r.get(0).value as Array<Array<FloatArray>>)[0]
                return meanNorm(h)
            }
        } finally { feeds.values.forEach { it.close() } }
    }

    override fun close() { sess.close() }

    companion object {
        fun meanNorm(h: Array<FloatArray>): FloatArray {
            val d = h[0].size; val m = FloatArray(d)
            for (row in h) for (k in 0 until d) m[k] += row[k] / h.size
            val norm = sqrt(m.sumOf { (it * it).toDouble() }).toFloat().coerceAtLeast(1e-12f)
            for (k in 0 until d) m[k] /= norm
            return m
        }
        fun cos(a: FloatArray, b: FloatArray): Double { var s = 0.0; for (k in a.indices) s += a[k] * b[k]; return s }
    }
}
