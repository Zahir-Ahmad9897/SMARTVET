package org.smartvet.app

/** Interim "is this cattle?" check, using the SSDLite detector the pipeline already runs (COCO classes).
 *  The photo model only knows FMD / LSD / Healthy, so without this ANY photo (a person, a dog, a page) gets one of them.
 *  Rule (UNVERIFIED, v1): no cattle-type box AND a confident (score >= minScore), large (>= minArea of the photo) box of
 *  another COCO class -> not cattle, ask for a new photo. Close-ups where the detector sees nothing still pass, so a
 *  landscape or a document is NOT caught. A proper cattle check needs its own model, measured on Kaggle. */
object Gate {
    const val MIN_SCORE = 0.6
    const val MIN_AREA = 0.2

    /** boxes in px x px detector coordinates. Returns the name of the non-cattle object seen, or null (= go on). */
    fun notCattle(boxes: Array<FloatArray>, scores: FloatArray, labels: LongArray, cattleIds: Set<Long>, px: Int,
                  animalScore: Double, minScore: Double = MIN_SCORE, minArea: Double = MIN_AREA): String? {
        if (scores.indices.any { labels[it] in cattleIds && scores[it] >= animalScore }) return null
        var best = -1
        for (i in scores.indices) {
            if (labels[i] in cattleIds || scores[i] < minScore) continue
            val b = boxes[i]
            val area = (b[2] - b[0]).toDouble() * (b[3] - b[1]) / (px.toDouble() * px)
            if (area >= minArea && (best < 0 || scores[i] > scores[best])) best = i
        }
        return if (best < 0) null else COCO.getOrNull(labels[best].toInt())?.takeIf { it != "N/A" } ?: "object ${labels[best]}"
    }

    /** torchvision COCO_V1 category names (index = label id). */
    val COCO = listOf("background", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
        "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A", "N/A", "handbag", "tie", "suitcase", "frisbee",
        "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "N/A", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
        "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A",
        "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush")
}
