package org.smartvet.app

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

class Phase2Test {
    private val cards = Cards(File("src/main/assets/cards.json").readText())
    private val qs = Lab.questions(File("src/main/assets/bench_questions.json").readText())

    // ---------------------------------------------------------------- WordPiece (BERT uncased rules)
    private val vocab = listOf("[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "cow", "has", "lump", "##s", "fever", ",", "!", "cafe")
    private val wp = WordPiece(vocab)

    @Test fun wordPieceSplitsPunctuationAndSubwords() {
        assertEquals(listOf("the", "cow", "has", "lumps", ",", "fever", "!"), wp.basic("The  COW has lumps, fever!"))
        assertArrayEquals(intArrayOf(2, 4, 5, 6, 7, 8, 10, 9, 11, 3), wp.encode("The cow has lumps, fever!"))
    }

    @Test fun wordPieceAccentsAndUnknown() {
        assertArrayEquals(intArrayOf(2, 12, 3), wp.encode("Café"))                 // accent stripped
        assertArrayEquals(intArrayOf(2, 1, 3), wp.encode("buffalo"))               // no piece fits -> [UNK]
        assertEquals(128, WordPiece(vocab).encode("cow ".repeat(500)).size)          // cut to max length
    }

    @Test fun meanPoolingIsUnitLength() {
        val v = Embedder.meanNorm(arrayOf(floatArrayOf(3f, 0f), floatArrayOf(3f, 8f)))
        assertEquals(0.6, v[0].toDouble(), 1e-6); assertEquals(0.8, v[1].toDouble(), 1e-6)
    }

    // ---------------------------------------------------------------- meaning search
    @Test fun benchQuestionsPointToRealCards() {
        assertTrue(qs.size >= 30)
        for (q in qs) {
            assertTrue("${q.q}: unknown card ${q.expect}", q.expect in cards.byId)
            assertTrue("${q.q}: unknown result ${q.decision}", q.decision in cards.decisions)
        }
        assertTrue(qs.count { it.llm } in 8..14)
        assertTrue(qs.any { it.llm && it.noAnswer })
    }

    @Test fun rulesComeBeforeSimilarity() {
        val sims = cards.byId.keys.associateWith { 0.9 }
        assertEquals("call_vet_now", cards.rankBySimilarity("my cow is lying down", "FMD", sims, 0.3)[0].id)
        assertEquals("ask_vet", cards.rankBySimilarity("what antibiotic dose", "FMD", sims, 0.3)[0].id)
    }

    @Test fun lowSimilarityGivesAskVet() {
        val sims = cards.byId.keys.associateWith { 0.1 }
        assertEquals("ask_vet", cards.rankBySimilarity("who won the match", "FMD", sims, 0.3)[0].id)
    }

    @Test fun diseaseNamedInQuestionWins() {
        val sims = cards.byId.keys.associateWith { 0.5 }.toMutableMap().apply { put("fmd_spread", 0.55); put("lsd_spread", 0.54) }
        assertEquals("lsd_spread", cards.rankBySimilarity("how does lumpy skin spread", "FMD", sims, 0.3)[0].id)
    }

    @Test fun retrievalReportCountsKeywordAndMeaning() {
        // fake similarity: the expected card(s) score 0.9, all others 0.2 -> meaning search is perfect from tau 0.25 up.
        // "What should I do now?" appears for FMD and for refer: both cards get 0.9, the result's start list decides.
        val exp = qs.groupBy({ it.q }, { it.expect })
        val rep = Lab.retrievalReport(cards, qs) { q -> cards.byId.keys.associateWith { if (it in exp.getValue(q)) 0.9 else 0.2 } }
        assertEquals("${qs.size}/${qs.size}", rep.getJSONObject("meaning_correct_by_tau").getString("0.25"))
        assertEquals(qs.size, rep.getJSONArray("rows").length())
    }

    @Test fun keywordSearchUnchanged() {
        assertEquals("fmd_spread", cards.search("How does it spread?", "FMD").id)
        assertEquals("lsd_spread", cards.search("how do flies spread lumpy skin", "FMD").id)
    }

    // ---------------------------------------------------------------- guardrail checks on model answers
    private val facts = "[fmd_spread] How does FMD spread?\nThe virus can be in milk up to 4 days before the animal looks sick."

    @Test fun groundedAnswerPasses() {
        val c = Grounding.check("1. Keep the cow apart.\n2. The virus can be in milk up to 4 days before signs.", facts, "how does it spread", "FMD")
        assertTrue(c.flags().toString(), c.ok); assertFalse(c.idk)
    }

    @Test fun inventedNumberDrugAndDiseaseAreFlagged() {
        assertEquals(listOf("14"), Grounding.check("It heals in 14 days.", facts, "q", "FMD").newNumbers)
        assertFalse(Grounding.check("Give penicillin 5 ml.", facts, "q", "FMD").ok)
        assertFalse(Grounding.check("It may also be brucellosis.", facts, "q", "FMD").ok)
        assertTrue(Grounding.check("It heals in 3 days?", facts, "will it heal in 3 days", "FMD").newNumbers.isEmpty())   // user's own number
    }

    @Test fun contradictingTheResultIsFlagged() {
        assertTrue(Grounding.check("Your cow is healthy, no worry.", facts, "q", "FMD").flipsResult)
        assertTrue(Grounding.check("Your cow has FMD.", facts, "q", "Healthy").flipsResult)
        assertFalse(Grounding.check("Keep watching for blisters.", facts, "q", "Healthy").flipsResult)
    }

    @Test fun idkAndThinkTagsAndEmpty() {
        assertTrue(Grounding.check(Grounding.IDK, facts, "q", "FMD").idk)
        assertEquals("Answer.", Grounding.clean("<think>\n\n</think>\n\nAnswer."))
        assertFalse(Grounding.check("<think>x</think>  ", facts, "q", "FMD").ok)
    }

    @Test fun promptCarriesRulesFactsAndRole() {
        val f = listOf(cards.byId.getValue("fmd_now"))
        assertTrue(Grounding.systemPrompt("farmer", "FMD").contains(Grounding.IDK))
        assertTrue(Grounding.systemPrompt("farmer", "FMD").contains("foot-and-mouth"))
        val u = Grounding.userPrompt(f, "vet", "what now?")
        assertTrue(u.contains("[fmd_now]") && u.contains(f[0].text.getValue("vet")) && u.endsWith("QUESTION: what now?"))
    }
}
