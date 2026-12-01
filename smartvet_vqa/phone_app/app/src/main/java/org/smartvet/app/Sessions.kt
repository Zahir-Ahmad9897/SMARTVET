package org.smartvet.app

import org.json.JSONArray
import org.json.JSONObject

/** A chat session = one entry of history.json: {time (= id), title?, role, decision, photo, score..., chat: [messages]}.
 *  decision/photo/score... are those of the LATEST photo checked in the chat ("none" = no photo yet); every photo and its
 *  result are also messages (from "user_photo" and "photo_model"). Entries from app 0.5 and older (one photo, result on the
 *  entry only) still open: the app shows their photo at the top. */
object Sessions {
    val RESULT_KEYS = listOf("decision", "photo", "score", "threshold", "mode", "ms", "box", "reason", "seen", "species", "warning")

    fun messages(r: JSONObject): List<JSONObject> = r.optJSONArray("chat")?.let { a -> (0 until a.length()).map { a.getJSONObject(it) } }.orEmpty()

    /** Name in the sidebar: set by the user, else the first question, else the photo result, else "New chat". */
    fun title(r: JSONObject, label: (String) -> String): String {
        r.optString("title").takeIf { it.isNotBlank() }?.let { return it }
        messages(r).firstOrNull { it.optString("from") in setOf("user_typed", "user_tapped") }?.optString("text")?.let { q ->
            return if (q.length <= 40) q else q.take(39).trimEnd() + "…"
        }
        val d = r.optString("decision", "none")
        return if (d == "none") "New chat" else "Photo: " + label(d)
    }

    /** Time of the last message (or creation), for the order in the sidebar. */
    fun lastTime(r: JSONObject): Long = maxOf(r.optLong("time"), messages(r).maxOfOrNull { it.optLong("time") } ?: 0L)

    fun ordered(h: JSONArray): List<JSONObject> = (0 until h.length()).map { h.getJSONObject(it) }.sortedByDescending { lastTime(it) }

    /** Every photo file of a chat (deleted together with it). */
    fun photos(r: JSONObject): List<String> =
        (listOf(r.optString("photo")) + messages(r).map { it.optString("photo") }).filter { it.isNotBlank() }.distinct()

    /** True for chats from app 0.5 and older: the photo is on the entry, not in the messages. */
    fun oldStylePhoto(r: JSONObject): Boolean =
        r.optString("photo").isNotBlank() && messages(r).none { it.optString("from") == "user_photo" }

    /** A new photo result becomes the chat's current result (the AI then talks about this one). */
    fun applyResult(r: JSONObject, res: JSONObject) {
        for (k in RESULT_KEYS) if (res.has(k)) r.put(k, res.get(k)) else r.remove(k)
    }
}
