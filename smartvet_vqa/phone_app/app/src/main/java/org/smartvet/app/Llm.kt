package org.smartvet.app

/** llama.cpp bridge (app/src/main/cpp/smartvet_llm.cpp). One model at a time; callers hold Llm.lock while using it. */
object Llm {
    val lock = Any()
    private var ready = false
    var systemInfo = ""
        private set
    /** Path of the loaded model file, or null. */
    @Volatile var loaded: String? = null
        private set

    @Synchronized fun init(nativeLibDir: String) {
        if (ready) return
        System.loadLibrary("smartvet_llm")
        systemInfo = nInit(nativeLibDir)
        ready = true
    }

    class Answer(val text: String, val promptTokens: Int, val promptMs: Double, val genTokens: Int, val genMs: Double, val firstTokenMs: Double) {
        val genTokPerS get() = if (genMs > 0) genTokens * 1000.0 / genMs else 0.0
        val totalMs get() = promptMs + genMs
    }

    /** Gets the text written so far (UTF-8) after each token; return false to stop. */
    fun interface Sink { fun onText(bytes: ByteArray): Boolean }

    /** "" if loaded, else the error. */
    fun load(path: String, nCtx: Int, threads: Int): String {
        loaded = null
        return nLoad(path, nCtx, threads).also { if (it.isEmpty()) loaded = path }
    }
    fun desc(): String = nDesc()
    fun bench(pp: Int, tg: Int, threads: Int): DoubleArray = nBench(pp, tg, threads)
    fun generate(system: String, user: String, maxTokens: Int, threads: Int, sink: Sink? = null): Answer {
        val text = String(nGenerate(system, user, maxTokens, threads, sink), Charsets.UTF_8)
        val s = nStats()
        return Answer(text, s[0].toInt(), s[1], s[2].toInt(), s[3], s[4])
    }
    fun unload() { loaded = null; nUnload() }

    private external fun nInit(libDir: String): String
    private external fun nLoad(path: String, nCtx: Int, threads: Int): String
    private external fun nDesc(): String
    private external fun nBench(pp: Int, tg: Int, threads: Int): DoubleArray
    private external fun nGenerate(system: String, user: String, maxTokens: Int, threads: Int, sink: Sink?): ByteArray
    private external fun nStats(): DoubleArray
    private external fun nUnload()
}
