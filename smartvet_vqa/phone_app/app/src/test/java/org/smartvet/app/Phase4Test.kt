package org.smartvet.app

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/** Sidebar chats, photos inside a chat, in-app update plan, interim not-cattle check, keyword fallback. */
class Phase4Test {
    private val cards = Cards(File("src/main/assets/cards.json").readText())
    private fun msg(from: String, text: String, time: Long, photo: String? = null) =
        JSONObject().put("from", from).put("text", text).put("time", time).also { if (photo != null) it.put("photo", photo) }
    private fun chat(vararg m: JSONObject) = JSONObject().put("time", 100L).put("photo", "").put("decision", "none").put("chat", JSONArray(m.toList()))

    @Test fun chatTitleIsUserNameElseFirstQuestionElseResult() {
        assertEquals("New chat", Sessions.title(chat(), { it }))
        val c = chat(msg("photo_model", "x", 1), msg("user_typed", "how does lumpy skin disease spread between cows in a village", 2))
        assertTrue(Sessions.title(c, { it }).endsWith("…")); assertTrue(Sessions.title(c, { it }).length <= 40)
        assertEquals("Photo: possible FMD", Sessions.title(chat().put("decision", "FMD"), { if (it == "FMD") "possible FMD" else it }))
        assertEquals("My cow", Sessions.title(c.put("title", "My cow"), { it }))
    }

    @Test fun chatsAreOrderedByLastMessage() {
        val a = chat(msg("user_typed", "a", 500)).put("time", 1L); val b = chat().put("time", 300L)
        assertEquals(listOf(1L, 300L), Sessions.ordered(JSONArray(listOf(b, a))).map { it.getLong("time") })
    }

    @Test fun newPhotoResultReplacesTheOldOneAndOldFieldsAreRemoved() {
        val r = chat().put("box", JSONArray(listOf(1, 2, 3, 4))).put("score", 0.9)
        Sessions.applyResult(r, JSONObject().put("photo", "2.jpg").put("decision", "retake").put("reason", "not_cattle").put("seen", "person"))
        assertEquals("retake", r.getString("decision")); assertEquals("person", r.getString("seen"))
        assertFalse(r.has("box")); assertFalse(r.has("score"))
    }

    @Test fun deletingAChatFindsAllItsPhotosAndOldChatsAreRecognised() {
        val r = chat(msg("user_photo", "", 1, "a.jpg"), msg("photo_model", "x", 2, "a.jpg"), msg("user_photo", "", 3, "b.jpg")).put("photo", "b.jpg")
        assertEquals(listOf("b.jpg", "a.jpg"), Sessions.photos(r))
        assertFalse(Sessions.oldStylePhoto(r))
        assertTrue(Sessions.oldStylePhoto(chat().put("photo", "old.jpg").put("decision", "FMD")))
    }

    private val ver = """{"versionCode": 112, "versionName": "0.6.12", "apk_bytes": 31000000, "cards_version": 2, "cards_bytes": 40000,
        "minilm": {"model_qint8_arm64.onnx": 23000000, "vocab.txt": 231508}}"""

    @Test fun updateDownloadsOnlyWhatChanged() {
        val r = Updater.parse(ver)
        val all = Updater.need(r, 111, 1, emptyMap())
        assertTrue(all.app); assertTrue(all.cards); assertEquals(listOf("model_qint8_arm64.onnx", "vocab.txt"), all.minilm)
        val none = Updater.need(r, 112, 2, mapOf("model_qint8_arm64.onnx" to 23000000L, "vocab.txt" to 231508L))
        assertTrue(none.nothing)
        val cut = Updater.need(r, 112, 2, mapOf("model_qint8_arm64.onnx" to 5L, "vocab.txt" to 231508L))     // half-downloaded file
        assertEquals(listOf("model_qint8_arm64.onnx"), cut.minilm); assertFalse(cut.app)
    }

    @Test fun cardsHaveAVersionForUpdates() {
        assertTrue(cards.version >= 1)
        assertEquals(cards.version, Cards.version(File("src/main/assets/cards.json").readText()))
    }

    private val cattle = setOf(19L, 20L, 21L)
    private fun b(x0: Float, y0: Float, x1: Float, y1: Float) = floatArrayOf(x0, y0, x1, y1)

    @Test fun notCattleCheck() {
        // a big, sure person and no cow -> not cattle
        assertEquals("person", Gate.notCattle(arrayOf(b(0f, 0f, 300f, 300f)), floatArrayOf(0.9f), longArrayOf(1), cattle, 320, 0.3))
        // a cow is also there -> go on
        assertNull(Gate.notCattle(arrayOf(b(0f, 0f, 300f, 300f), b(10f, 10f, 100f, 100f)), floatArrayOf(0.9f, 0.5f), longArrayOf(1, 21), cattle, 320, 0.3))
        // small person (a hand at the edge) or unsure detection -> go on (close-ups must pass)
        assertNull(Gate.notCattle(arrayOf(b(0f, 0f, 60f, 60f)), floatArrayOf(0.95f), longArrayOf(1), cattle, 320, 0.3))
        assertNull(Gate.notCattle(arrayOf(b(0f, 0f, 300f, 300f)), floatArrayOf(0.4f), longArrayOf(1), cattle, 320, 0.3))
        // nothing detected (skin close-up) -> go on
        assertNull(Gate.notCattle(arrayOf(), floatArrayOf(), longArrayOf(), cattle, 320, 0.3))
        assertEquals("dog", Gate.notCattle(arrayOf(b(20f, 20f, 300f, 300f)), floatArrayOf(0.8f), longArrayOf(18), cattle, 320, 0.3))
    }

    @Test fun withoutMeaningSearchTheKeywordCardIsUsed() {
        assertEquals("call_vet_now", (Chat.planKeyword(cards, "my cow is lying down", "none") as Chat.Plan.Direct).card.id)
        assertEquals("ask_vet", (Chat.planKeyword(cards, "who won the match", "none") as Chat.Plan.Direct).card.id)
        assertTrue(Chat.planKeyword(cards, "how does lumpy skin disease spread", "none") is Chat.Plan.Model)
    }
}
