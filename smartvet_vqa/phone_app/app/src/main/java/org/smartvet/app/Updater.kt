package org.smartvet.app

import org.json.JSONObject
import java.io.File
import java.net.HttpURLConnection
import java.net.URL

/** "Check for update": reads version.json from the GitHub release and downloads only the parts that changed:
 *  the app (APK, only when the code changed), the fact cards (cards.json, a few KB), the meaning-search model (MiniLM,
 *  23 MB, once). Internet is used only when the user taps the button. */
object Updater {
    const val BASE = "https://github.com/Zahir-Ahmad9897/SMARTVET/releases/download/smartvet-app/"

    class Remote(val versionCode: Int, val versionName: String, val apkBytes: Long, val cardsVersion: Int, val cardsBytes: Long,
                 val minilm: Map<String, Long>)

    fun parse(json: String): Remote {
        val o = JSONObject(json)
        val m = o.getJSONObject("minilm")
        return Remote(o.getInt("versionCode"), o.getString("versionName"), o.getLong("apk_bytes"), o.getInt("cards_version"),
            o.getLong("cards_bytes"), m.keys().asSequence().associateWith { m.getLong(it) })
    }

    /** What needs downloading. haveMinilm = file name -> size on the phone (missing files absent). */
    class Need(val app: Boolean, val cards: Boolean, val minilm: List<String>) {
        val nothing get() = !app && !cards && minilm.isEmpty()
    }
    fun need(r: Remote, myCode: Int, myCards: Int, haveMinilm: Map<String, Long>): Need =
        Need(r.versionCode > myCode, r.cardsVersion > myCards, r.minilm.filter { (f, n) -> haveMinilm[f] != n }.keys.sorted())

    private fun open(url: String): HttpURLConnection = (URL(url).openConnection() as HttpURLConnection).apply {
        connectTimeout = 15000; readTimeout = 30000; instanceFollowRedirects = true
        setRequestProperty("User-Agent", "SmartVet-app")
    }

    fun fetchText(url: String): String = open(url).run {
        try { require(responseCode == 200) { "HTTP $responseCode for ${url.substringAfterLast('/')}" }; inputStream.use { String(it.readBytes(), Charsets.UTF_8) } }
        finally { disconnect() }
    }

    /** Downloads to dest.part, checks the size, then renames to dest. */
    fun download(url: String, dest: File, expected: Long, progress: (Long) -> Unit) {
        val part = File(dest.path + ".part"); dest.parentFile?.mkdirs()
        val c = open(url)
        try {
            require(c.responseCode == 200) { "HTTP ${c.responseCode} for ${dest.name}" }
            c.inputStream.use { inp ->
                part.outputStream().use { o ->
                    val buf = ByteArray(1 shl 16); var done = 0L; var shown = 0L
                    while (true) {
                        val n = inp.read(buf); if (n < 0) break
                        o.write(buf, 0, n); done += n
                        if (done - shown >= (1L shl 20)) { shown = done; progress(done) }
                    }
                }
            }
        } finally { c.disconnect() }
        if (expected > 0 && part.length() != expected) { part.delete(); error("${dest.name}: got ${part.length()} bytes, expected $expected (download cut?)") }
        dest.delete(); require(part.renameTo(dest)) { "could not save ${dest.name}" }
    }
}
