package dev.pilivr.zipplayer

/** Public content only. Never start login, save addresses or log request headers. */
object NetworkTest {
    @JvmStatic fun main(args: Array<String>) {
        val api = Bili()
        var errors = 0
        fun probe(tag: String, required: Boolean = true, block: () -> String) {
            try {
                val label = block()
                println("PASS $tag $label")
            } catch (e: Exception) {
                if (required) errors++
                val type = if (e is Problem) e.hint else e.javaClass.simpleName
                println("${if (required) "FAIL" else "WARN"} $tag $type")
            }
        }
        val id = "BV1GJ411x7h7"
        var info: Info? = null
        var tracks: Tracks? = null
        probe("guest") { check(api.member() == null); "no stored session" }
        for (route in listOf(Route.HOME,Route.POPULAR,Route.RESULTS,Route.RELATED)) {
            probe(route.name) {
                val list = api.feed(Request(route,query=if (route == Route.RESULTS) "海洋纪录片" else id)).videos
                check(list.isNotEmpty() && list.any { it.poster.isNotBlank() })
                "${list.size} videos · covers=${list.count { it.poster.isNotBlank() }}"
            }
        }
        probe("suggestions",false) { val s = api.suggestions("haiyang"); "${s.size} candidates" }
        probe("detail") {
            val view = api.detail(id)
            info = view
            check(view.video.cid > 0 && view.parts.isNotEmpty())
            "parts=${view.parts.size} duration=${view.video.duration}s"
        }
        val v = info
        if (v != null) {
            probe("thumbnail") { "${Web.image(v.video.poster).size} bytes" }
            probe("replies",false) { "${api.comments(v.aid,1).size} replies" }
            probe("play") {
                val t = api.stream(id, v.parts.first().cid, 80)
                tracks = t
                "${qualityName(t.quality)} ${t.codec} ${t.width}x${t.height} audio=${t.audio.isNotEmpty()}"
            }
        }
        tracks?.let { pair ->
            for ((kind, url) in listOf("video" to pair.video,"audio" to pair.audio)) {
                probe(kind) {
                    require(url.isNotEmpty())
                    val c = Web.connect(url)
                    try {
                        // The player follows HTTPS CDN redirects. Never attach account cookies.
                        c.instanceFollowRedirects = true
                        c.setRequestProperty("Range","bytes=0-32767")
                        if (c.responseCode !in listOf(200,206)) throw Problem("HTTP ${c.responseCode}")
                        check(c.url.protocol == "https")
                        val data = c.inputStream.use { it.readNBytes(32768) }
                        check(data.size == 32768 && String(data,4,4) == "ftyp")
                        "HTTP ${c.responseCode} · ISO BMFF · ${data.size} bytes"
                    } finally { c.disconnect() }
                }
            }
        }
        check(errors == 0) { "$errors guest checks failed" }
    }
}
