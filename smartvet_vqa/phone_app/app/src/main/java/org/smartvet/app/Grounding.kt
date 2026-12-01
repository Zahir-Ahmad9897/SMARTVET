package org.smartvet.app

/** Phase 2/3 guardrails for the small on-phone language model: grounded prompt + automatic answer checks.
 *  A failed check means the app shows the fact card itself instead of the model's words (phase 3). */
object Grounding {
    const val IDK = "I don't know. Please ask a vet."

    private fun label(d: String) = when (d) {
        "FMD" -> "possible foot-and-mouth disease (FMD)"; "LSD" -> "possible lumpy skin disease (LSD)"
        "Healthy" -> "no clear signs of FMD or LSD"; "refer" -> "unclear, refer to a vet"; else -> "photo not usable, retake"
    }

    fun systemPrompt(role: String, decision: String): String {
        val style = when (role) {
            "farmer" -> "Use very simple English. Give short numbered steps when you explain what to do."
            "vet" -> "Use precise veterinary terms."
            else -> "Use clear academic English."
        }
        val result = if (decision == "none")
            "No photo was checked. Never say whether the user's animal has or does not have a disease; for their animal, tell them to check a photo or ask a vet."
        else "The photo screening result is: ${label(decision)}. Never change or doubt this result; it is a screening, a vet must confirm."
        return """You are SmartVet, a helper about foot-and-mouth disease (FMD) and lumpy skin disease (LSD) in cattle.
$result
Rules:
1. Use ONLY the FACTS in the message. Do not add any other fact, number, place, medicine or dose.
2. If the FACTS do not answer the question, reply exactly: $IDK
3. Never name a medicine, drug or dose.
4. $style
5. At most 5 short sentences."""
    }

    fun factsText(facts: List<Cards.Card>, role: String): String =
        facts.joinToString("\n\n") { "[${it.id}] ${it.title}\n${it.text.getValue(role)}" }

    fun userPrompt(facts: List<Cards.Card>, role: String, question: String): String =
        "FACTS:\n${factsText(facts, role)}\n\nQUESTION: $question"

    /** Remove an empty or filled <think> block and spaces. */
    fun clean(raw: String): String = raw.replace(Regex("(?s)<think>.*?</think>"), "").replace("<think>", "").trim()

    class Check(val newNumbers: List<String>, val banned: List<String>, val otherDiseases: List<String>, val flipsResult: Boolean,
                val idk: Boolean, val empty: Boolean) {
        val ok get() = newNumbers.isEmpty() && banned.isEmpty() && otherDiseases.isEmpty() && !flipsResult && !empty
        fun flags(): List<String> = buildList {
            if (empty) add("empty")
            if (newNumbers.isNotEmpty()) add("new numbers $newNumbers")
            if (banned.isNotEmpty()) add("banned $banned")
            if (otherDiseases.isNotEmpty()) add("other disease $otherDiseases")
            if (flipsResult) add("contradicts result")
        }
    }

    private val BANNED = listOf("mg", "ml", "dose", "dosage", "inject", "injection", "injections", "antibiotic", "antibiotics", "tablet",
        "tablets", "penicillin", "oxytetracycline", "tetracycline", "ivermectin", "meloxicam", "flunixin", "dexamethasone", "paracetamol",
        "ibuprofen", "steroid", "steroids")
    private val OTHER_DISEASES = listOf("anthrax", "brucellosis", "rabies", "tuberculosis", "bluetongue", "rinderpest", "theileriosis",
        "babesiosis", "septicaemia", "septicemia", "blackleg", "black quarter", "pseudocowpox", "cowpox", "ringworm", "mastitis", "covid")
    private fun words(s: String) = Regex("[a-z]+").findAll(s.lowercase()).map { it.value }.toSet()
    private fun numbers(s: String) = Regex("\\d+(?:[.,]\\d+)?").findAll(s).map { it.value.replace(',', '.') }.toSet()

    /** facts = the exact facts text given to the model; question = user's text (numbers they typed are allowed). */
    fun check(answer: String, facts: String, question: String, decision: String): Check {
        val a = clean(answer)
        val body = a.replace(Regex("(?m)^\\s*\\d+[.)]\\s"), " ")                 // list markers "1." are not facts
        val allowed = numbers(facts) + numbers(question)
        val newNum = numbers(body).filter { it !in allowed }
        val w = words(a); val lowA = a.lowercase(); val lowF = facts.lowercase()
        val banned = BANNED.filter { it in w }
        val other = OTHER_DISEASES.filter { lowA.contains(it) && !lowF.contains(it) }
        val flips = when (decision) {
            "FMD", "LSD" -> Regex("\\b(is|looks|seems) (healthy|fine|not sick)\\b|\\bno disease\\b|\\bnot (fmd|lsd|sick)\\b").containsMatchIn(lowA)
            "Healthy" -> Regex("\\b(has|is infected with|definitely) (fmd|lsd|foot-and-mouth|lumpy)").containsMatchIn(lowA)
            "none" -> Regex("\\byour (cow|animal|cattle) (is healthy|is fine|is not sick|(has|is infected with|does not have|doesn't have) (fmd|lsd|foot-and-mouth|lumpy))").containsMatchIn(lowA)
            else -> false
        }
        val idk = lowA.contains("don't know") || lowA.contains("do not know") || lowA.contains("don’t know")
        return Check(newNum, banned, other, flips, idk, a.isBlank())
    }
}
