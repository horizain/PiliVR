package dev.pilivr.zipplayer

import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import org.json.JSONArray
import org.json.JSONObject

internal fun JSONArray?.objects(): List<JSONObject> {
    val a = this ?: return emptyList()
    return (0 until a.length()).mapNotNull { a.optJSONObject(it) }
}
internal fun JSONObject?.str(name: String): String =
    this?.optString(name,"")?.takeUnless { it == "null" }.orEmpty()
internal fun JSONObject?.num(name: String) = this?.optLong(name,0) ?: 0L

class Bili(private val http: BiliHttp = BiliHttp()) : Catalogue {
    @Volatile private var memberId = 0L
    private val pageSize = 18
    private fun data(path: String, map: Map<String,Any>, signed: Boolean = false) =
        http.get(path, map, signed).optJSONObject("data") ?: JSONObject()

    override fun member(): Member? {
        val response=http.nav()
        val code=response.optInt("code",-1)
        if(code!=0 && code!=-101)throw Problem("账号服务暂不可用  ·  $code",code)
        val n = response.optJSONObject("data")
        if (n == null || !n.optBoolean("isLogin") || n.num("mid") <= 0) return null
        memberId = n.num("mid")
        return Member(memberId, n.str("uname"), Web.poster(n.str("face")))
    }
    override fun loginCode(): QR {
        http.cancelLogin()
        val attempt = http.loginGeneration()
        val response = http.passport("generate", emptyMap())
        val link = Web.scan(response.str("url"))
        val ticket = response.str("qrcode_key")
        if (link.isEmpty() || ticket.isEmpty()) throw Problem("暂时无法生成二维码")
        return QR(link, ticket, attempt)
    }
    override fun poll(qr: QR): LoginStatus {
        if (qr.attempt != http.loginGeneration()) return LoginStatus.EXPIRED
        return when (val code=http.passport("poll",mapOf("qrcode_key" to qr.ticket),qr.attempt).optInt("code",-1)) {
            86101 -> LoginStatus.WAITING
            86090 -> LoginStatus.SCANNED
            86038 -> LoginStatus.EXPIRED
            0 -> LoginStatus.SUCCESS
            else -> throw Problem("登录未完成，请刷新二维码  ·  $code",code)
        }
    }
    override fun cancelLogin() = http.cancelLogin()
    override fun signOut() {
        memberId = 0
        http.clear()
    }

    override fun regionFeed(rid: Int, page: Int, ranking: Boolean): Feed {
        val pn = page.coerceAtLeast(1)
        if (ranking) {
            val d = data("/x/web-interface/ranking/v2", mapOf("rid" to rid, "type" to "all"), true)
            return Feed(d.optJSONArray("list").objects().mapNotNull(::video), more = false)
        }
        if (rid == 0) {
            val d = data("/x/web-interface/popular", mapOf("pn" to pn, "ps" to pageSize))
            return Feed(d.optJSONArray("list").objects().mapNotNull(::video), !d.optBoolean("no_more"))
        }
        val d = runCatching {
            data("/x/web-interface/dynamic/region", mapOf("rid" to rid, "pn" to pn, "ps" to pageSize))
        }.getOrNull()
        val list = d?.optJSONArray("archives").objects().orEmpty().mapNotNull(::video)
        if (list.isNotEmpty()) return Feed(list, more = pn < 10)
        val fallback = runCatching {
            data("/x/web-interface/ranking/v2", mapOf("rid" to rid, "type" to "all"), true)
                .optJSONArray("list").objects().mapNotNull(::video)
        }.getOrDefault(emptyList())
        return Feed(fallback, more = false)
    }

    override fun popularFeed(mode: Int, page: Int): Feed {
        val pn = page.coerceAtLeast(1)
        return when (mode) {
            1 -> {
                val d = data("/x/web-interface/ranking/v2", mapOf("rid" to 0, "type" to "all"), true)
                Feed(d.optJSONArray("list").objects().mapNotNull(::video), more = false)
            }
            2 -> {
                val d = data("/x/web-interface/popular/precious", mapOf("page_size" to 20, "page" to pn))
                Feed(d.optJSONArray("list").objects().mapNotNull(::video), more = false)
            }
            else -> {
                val d = data("/x/web-interface/popular", mapOf("pn" to pn, "ps" to pageSize))
                Feed(d.optJSONArray("list").objects().mapNotNull(::video), !d.optBoolean("no_more"))
            }
        }
    }

    override fun liveFeed(areaId: Int, page: Int, following: Boolean): Feed {
        val pn = page.coerceAtLeast(1)
        if (following) {
            if (memberId <= 0) throw Problem("请先登录 B 站", -101)
            val d = http.getLive("/xlive/web-ucenter/user/following",
                mapOf("page" to pn, "page_size" to 24)).optJSONObject("data") ?: JSONObject()
            val list = d.optJSONArray("list").objects()
                .filter { it.optInt("live_status", 1) == 1 }.mapNotNull(::liveRoom)
            return Feed(list, more = list.size >= 24)
        }
        val args = mapOf("platform" to "web", "parent_area_id" to areaId, "area_id" to 0,
            "page" to pn, "page_size" to 24)
        val d = http.getLive("/xlive/web-interface/v1/second/getList", args, true)
            .optJSONObject("data") ?: JSONObject()
        val list = d.optJSONArray("list").objects().mapNotNull(::liveRoom)
        if (areaId == 0 && list.isEmpty()) {
            val fallback = runCatching {
                http.getLive("/xlive/web-interface/v1/index/getList",
                    mapOf("platform" to "web", "page" to pn, "page_size" to 24), true)
                    .optJSONObject("data")
            }.getOrNull()
            if (fallback != null) {
                return Feed(fallback.optJSONArray("list").objects().mapNotNull(::liveRoom),
                    fallback.optInt("has_more") == 1)
            }
        }
        return Feed(list, more = d.optInt("has_more") == 1)
    }

    override fun liveStream(roomId: Long, quality: Int): Tracks {
        require(roomId > 0)
        val liveQn = when (quality) {
            0, 120 -> 10000
            112 -> 400
            80 -> 250
            64 -> 150
            32 -> 80
            else -> 10000
        }
        val args = mapOf("room_id" to roomId, "protocol" to "0,1", "format" to "0,1,2",
            "codec" to "0,1", "qn" to liveQn, "ptype" to 8, "platform" to "web",
            "dolby" to 5, "panorama" to 1)
        val data = http.getLive("/xlive/web-room/v2/index/getRoomPlayInfo", args)
            .optJSONObject("data") ?: throw Problem("直播未返回播放信息")
        return liveTracks(data)
    }

    override fun liveDanmuInfo(roomId: Long): LiveDanmuInfo? {
        val d = http.getLive("/xlive/web-room/v1/index/getDanmuInfo",
            mapOf("id" to roomId, "type" to 0), true).optJSONObject("data") ?: return null
        val token = d.str("token")
        val hosts = d.optJSONArray("host_list").objects().mapNotNull { item ->
            val h = item.str("host")
            if (h.isBlank()) null else h to (item.optInt("wss_port", 443).takeIf { it > 0 } ?: 443)
        }.distinct()
        val first = hosts.firstOrNull() ?: return null
        if (token.isBlank()) return null
        return LiveDanmuInfo(token, first.first, first.second, memberId, hosts)
    }

    override fun danmakuSegment(cid: Long, segmentIndex: Int): ByteArray {
        val params = mapOf("type" to 1, "oid" to cid, "segment_index" to segmentIndex)
        val unsigned = runCatching { http.getBytes("/x/v2/dm/web/seg.so", params, false) }.getOrNull()
        if (unsigned != null && unsigned.isNotEmpty()) return unsigned
        return http.getBytes("/x/v2/dm/web/seg.so", params, true)
    }

    override fun danmakuListXml(cid: Long): ByteArray =
        http.getBytes("/x/v1/dm/list.so", mapOf("oid" to cid), false)

    override fun reportHistory(aid: Long, cid: Long, progressSec: Long) {
        if (memberId <= 0 || aid <= 0 || cid <= 0) return
        runCatching {
            http.post("/x/v2/history/report",
                mapOf("aid" to aid, "cid" to cid, "progress" to progressSec.coerceAtLeast(0)))
        }
    }

    override fun toggleLike(aid: Long, like: Boolean): Boolean {
        if (memberId <= 0 || aid <= 0) return false
        return runCatching {
            http.post("/x/web-interface/archive/like",
                mapOf("aid" to aid, "like" to if (like) 1 else 2))
            true
        }.getOrDefault(false)
    }

    override fun hasLiked(aid: Long): Boolean {
        if (memberId <= 0 || aid <= 0) throw Problem("无法查询点赞状态")
        return when (http.get("/x/web-interface/archive/has/like", mapOf("aid" to aid)).optInt("data", -1)) {
            0 -> false
            1 -> true
            else -> throw Problem("无法查询点赞状态")
        }
    }

    override fun addCloudLater(bvid: String): Boolean {
        if (memberId <= 0 || !idPattern.matches(bvid)) return false
        return runCatching {
            http.post("/x/v2/history/toview/add", mapOf("bvid" to bvid))
            true
        }.getOrDefault(false)
    }

    override fun removeCloudLater(aid: Long): Boolean {
        if (memberId <= 0 || aid <= 0) return false
        return runCatching {
            http.post("/x/v2/history/toview/del", mapOf("aid" to aid))
            true
        }.getOrDefault(false)
    }
    override fun feed(r: Request): Feed {
        val page = r.page.coerceAtLeast(1)
        val pg = mapOf("pn" to page, "ps" to pageSize)
        return when (r.route) {
            Route.HOME -> {
                val index = (r.refreshIdx + (page - 1)).coerceAtLeast(0)
                val values = mapOf("version" to 1,"feed_version" to "V8","homepage_ver" to 1,"ps" to pageSize,
                    "fresh_idx" to index,"brush" to index,"fresh_type" to 4)
                val items = data("/x/web-interface/wbi/index/top/feed/rcmd",values,true).optJSONArray("item")
                val list = items.objects().filter { it.str("goto") == "av" }.mapNotNull(::video).distinctBy { it.id }
                Feed(list, list.isNotEmpty())
            }
            Route.POPULAR -> {
                val d = data("/x/web-interface/popular", pg)
                Feed(d.optJSONArray("list").objects().mapNotNull(::video), !d.optBoolean("no_more"))
            }
            Route.RESULTS -> {
                val args = mapOf("search_type" to "video", "keyword" to r.query, "page" to page,
                    "page_size" to 20, "platform" to "pc", "web_location" to 1430654)
                val d = data("/x/web-interface/wbi/search/type",args,true)
                Feed(d.optJSONArray("result").objects().mapNotNull(::video), page < d.optInt("numPages"))
            }
            Route.RELATED -> {
                val d = http.get("/x/web-interface/archive/related",mapOf("bvid" to r.query))
                Feed(d.optJSONArray("data").objects().mapNotNull(::video).filterNot { it.id == r.query })
            }
            Route.FOLLOW -> {
                val args = mapOf("type" to "video","offset" to r.cursor,"page" to page,"features" to "itemOpusStyle")
                val d = data("/x/polymer/web-dynamic/v1/feed/all",args)
                val list = d.optJSONArray("items").objects().mapNotNull { it ->
                    val modules = it.optJSONObject("modules") ?: return@mapNotNull null
                    val a = modules.optJSONObject("module_dynamic")?.optJSONObject("major")?.optJSONObject("archive")
                        ?: return@mapNotNull null
                    video(a)?.copy(creator = modules.optJSONObject("module_author").str("name"))
                }
                Feed(list, d.optBoolean("has_more") && d.str("offset") != r.cursor, d.str("offset"))
            }
            Route.CLOUD_LATER -> {
                val d = data("/x/v2/history/toview/web",pg + mapOf("viewed" to 0,"asc" to 0,"key" to "",
                    "need_split" to true,"web_location" to "333.881"),true)
                Feed(d.optJSONArray("list").objects().mapNotNull(::video), d.num("count") > page*pageSize)
            }
            Route.CLOUD_HISTORY -> {
                val cur = r.cursor.split("/")
                val d = data("/x/web-interface/history/cursor",mapOf("type" to "archive", "ps" to pageSize,
                    "max" to cur.first().ifEmpty { "0" },"view_at" to cur.getOrElse(1) { "0" }))
                val next = d.optJSONObject("cursor")
                val cursor = next.num("max").toString() + "/" + next.num("view_at")
                val list = d.optJSONArray("list").objects().mapNotNull { item ->
                    val hist = item.optJSONObject("history") ?: return@mapNotNull null
                    video(item.put("bvid", hist.str("bvid")).put("cid", hist.num("cid")))?.copy(
                        creator = item.str("author_name"), part = hist.optInt("page",1).coerceAtLeast(1))
                }
                Feed(list, next.num("max") != 0L && cursor != r.cursor, cursor)
            }
            Route.FAVORITES -> {
                val d = data("/x/v3/fav/resource/list",pg + mapOf("media_id" to r.query,"order" to "mtime","type" to 0,"tid" to 0))
                Feed(d.optJSONArray("medias").objects().mapNotNull(::video), d.optBoolean("has_more"))
            }
            else -> error("No HTTP feed for " + r.route)
        }
    }
    override fun folders(): List<Group> {
        if (memberId <= 0) throw Problem("请先登录 B 站",-101)
        val d = data("/x/v3/fav/folder/created/list-all",mapOf("up_mid" to memberId))
        return d.optJSONArray("list").objects().map { Group(it.num("id"),it.str("title"),it.optInt("media_count")) }
    }
    override fun detail(id: String): Info {
        require(idPattern.matches(id))
        val o = data("/x/web-interface/view",mapOf("bvid" to id))
        val v = video(o) ?: throw Problem("当前内容不支持播放")
        val parts = o.optJSONArray("pages").objects().filter { it.num("cid") > 0 }.mapIndexed { i, item ->
            Part(item.num("cid"), i+1, clean(item.str("part")), item.num("duration"))
        }.ifEmpty { listOf(Part(v.cid,1,v.title,v.duration)) }
        val stamp = o.num("pubdate")
        val date = if (stamp > 0) SimpleDateFormat("yyyy.MM.dd", Locale.ROOT).format(Date(stamp*1000)) else ""
        return Info(v, parts, clean(o.str("desc")).take(8000), o.optJSONObject("stat").num("danmaku"),
            date, o.num("aid"), Web.poster(o.optJSONObject("owner").str("face")))
    }
    override fun stream(id: String, cid: Long, quality: Int): Tracks {
        require(idPattern.matches(id) && cid > 0)
        val allowed = intArrayOf(16, 32, 64, 80, 112, 116, 120)
        val qn = when {
            quality == 0 -> 80
            quality in allowed -> quality
            else -> 80
        }
        val args = mapOf("bvid" to id, "cid" to cid, "qn" to qn,"fnval" to 4048,"fnver" to 0,
            "fourk" to if (qn >= 112 || quality == 0) 1 else 0)
        return tracks(data("/x/player/wbi/playurl",args,true), quality)
    }
    override fun comments(aid: Long, page: Int): List<Reply> {
        val d = data("/x/v2/reply",mapOf("type" to 1,"oid" to aid,"pn" to page,"ps" to 12,"sort" to 2))
        return d.optJSONArray("replies").objects().mapNotNull {
            val body = clean(it.optJSONObject("content").str("message"))
            if (body.isBlank()) null else Reply(it.optJSONObject("member").str("uname"), body, it.num("like"))
        }
    }
    override fun suggestions(query: String): List<String> {
        if (query.isBlank()) return emptyList()
        val d = data("/x/web-interface/suggest",mapOf("term" to query,"highlight" to 0,
            "spmid" to "333.1365","web_location" to "333.1365"),true)
        return d.optJSONObject("result")?.optJSONArray("tag").objects().map {
            clean(it.str("term").ifEmpty { it.str("name") })
        }.filter { it.isNotBlank() }.distinct().take(6)
    }

    companion object {
        val idPattern = Regex("BV[0-9a-zA-Z]{10}")
        private val html = Regex("<[^>]{1,180}>")
        fun clean(s: String): String = s.replace(html,"").replace("&lt;","<").replace("&gt;",">")
            .replace("&quot;","\"").replace("&#39;","'").replace("&nbsp;"," ").replace("&amp;","&")
            .replace(Regex("\\s+")," ").trim()
        private fun seconds(raw: String): Long {
            if (raw.isEmpty()) return 0
            return raw.split(':').fold(0L) { t, s -> t * 60 + (s.toLongOrNull() ?: 0) }.coerceIn(0,8640000)
        }
        fun video(o: JSONObject): Video? {
            val id = o.str("bvid").ifBlank { o.str("bv_id") }
            if (!idPattern.matches(id)) return null
            val title = clean(o.str("title"))
            if (title.isEmpty()) return null
            val name = o.optJSONObject("owner").str("name").ifBlank {
                o.str("author").ifBlank { o.optJSONObject("upper").str("name") }
            }
            val cover = o.str("pic").ifBlank { o.str("cover") }
            val stats = o.optJSONObject("stat")
            val time = seconds(o.str("duration").ifEmpty { o.str("duration_text") })
            val views = listOf(stats.num("view"),stats.num("play"),o.num("play"),o.optJSONObject("cnt_info").num("play")).max()
            return Video(id,title,clean(name),Web.poster(cover),time,views,o.num("cid"),
                position = o.num("progress").coerceAtLeast(0),
                aid = o.num("aid").takeIf { it > 0 } ?: o.num("id"))
        }
        private fun mediaRank(u: String): Int {
            val uri = runCatching { java.net.URI(u) }.getOrNull() ?: return 3
            val host = uri.host?.lowercase(java.util.Locale.ROOT).orEmpty()
            val stdPort = uri.port == -1 || uri.port == 443
            val isMcdn = host.contains("mcdn.") || host.contains("mountaintoys.") || host.contains("szbdyd.")
            return when {
                stdPort && !isMcdn && (host.endsWith(".bilivideo.com") || host.endsWith(".hdslb.com") || host.endsWith(".akamaized.net")) -> 0
                stdPort && !isMcdn -> 1
                !isMcdn -> 2
                else -> 3
            }
        }
        // Some responses use a nonstandard edge port or PCDN host as baseUrl and put the
        // official HTTPS CDN on 443 in backupUrl. Prefer official 443 CDN, keep PCDN as fallback.
        private fun urls(item: JSONObject): List<String> {
            val values = item.optJSONArray("backupUrl") ?: item.optJSONArray("backup_url")
            val first = item.str("baseUrl").ifBlank { item.str("base_url") }.ifBlank { item.str("url") }
            return (listOf(first) + List(values?.length() ?: 0) { values!!.optString(it) })
                .map(Web::media).filter(String::isNotEmpty).distinct().sortedBy(::mediaRank)
        }
        private fun url(item: JSONObject) = urls(item).firstOrNull().orEmpty()
        private fun backup(item: JSONObject) = urls(item).getOrNull(1).orEmpty()
        fun tracks(data: JSONObject, preferred: Int): Tracks {
            val dash = data.optJSONObject("dash")
            if (dash == null) {
                val muxed = data.optJSONArray("durl").objects()
                if (muxed.size == 1) {
                    val media = url(muxed.first())
                    if (media.isNotEmpty()) return Tracks(media,"",data.optInt("quality"),0,0,"MP4",backup(muxed[0]))
                }
                throw Problem("没有可播放的视频轨道，请检查账号权限")
            }
            val video = dash.optJSONArray("video").objects().filter { it.optInt("id") in 1..120 && url(it).isNotBlank() }
            val levels = video.map { it.optInt("id") }
            val cap = if (preferred <= 0) 116 else preferred
            val chosen = levels.filter { it <= cap }.maxOrNull() ?: levels.minOrNull()
                ?: throw Problem("未返回可用画质，请检查账号或视频权限")
            val track = video.filter { it.optInt("id") == chosen }.minBy { item ->
                val codec = item.str("codecs").substringBefore('.')
                if (chosen >= 112) {
                    when (codec) {
                        "hev1", "hvc1" -> 0
                        "avc1" -> 1
                        "av01" -> 2
                        else -> 3
                    }
                } else {
                    when (codec) {
                        "avc1" -> 0
                        "hev1", "hvc1" -> 1
                        "av01" -> 2
                        else -> 3
                    }
                }
            }
            val audios = dash.optJSONArray("audio").objects().filter { url(it).isNotBlank() }
            val preferredAudio = audios.filter {
                it.str("codecs").substringBefore('.').lowercase() in setOf("mp4a", "opus", "flac")
            }
            val audio = (preferredAudio.ifEmpty { audios }).maxByOrNull { it.num("bandwidth") }
            if (audio == null && (dash.optJSONArray("audio")?.length() ?: 0) > 0) throw Problem("没有可用的音频地址")
            return Tracks(url(track), audio?.let(::url).orEmpty(), chosen, track.optInt("width"),
                track.optInt("height"), track.str("codecs").substringBefore('.'), backup(track),
                audio?.let(::backup).orEmpty(), isDash = true)
        }
        fun liveRoom(o: JSONObject): Video? {
            if (o.optInt("live_status", 1) != 1) return null
            val roomId = o.num("room_id").takeIf { it > 0 } ?: o.num("roomid")
            if (roomId <= 0) return null
            val title = clean(o.str("title"))
            if (title.isEmpty()) return null
            val cover = o.str("cover").ifBlank { o.str("cover_from_room") }.ifBlank { o.str("user_cover") }
            val area = o.str("areaName").ifBlank { o.str("areaname").ifBlank { o.str("area_name") } }
            return Video(id = "live:$roomId", title = title,
                creator = clean(o.str("uname").ifBlank { o.str("name") }),
                poster = Web.poster(cover), views = o.optLong("online", 0L),
                subtitle = clean(area), isLive = true, roomId = roomId)
        }
        fun liveTracks(data: JSONObject): Tracks {
            val streams = data.optJSONObject("playurl_info")?.optJSONObject("playurl")
                ?.optJSONArray("stream").objects()
            data class Candidate(val protocol: Int, val format: Int, val codecRank: Int, val qn: Int,
                                 val codecName: String, val primary: String, val backup: String)
            val candidates = mutableListOf<Candidate>()
            for (stream in streams.orEmpty()) {
                val protocolRank = when (stream.str("protocol_name")) {
                    "http_hls" -> 0
                    "http_stream" -> 1
                    else -> continue
                }
                for (format in stream.optJSONArray("format").objects()) {
                    val formatName = format.str("format_name")
                    val formatRank = when {
                        protocolRank == 0 && formatName == "fmp4" -> 0
                        protocolRank == 0 && formatName == "ts" -> 1
                        protocolRank == 1 && formatName == "flv" -> 0
                        else -> continue
                    }
                    for (codec in format.optJSONArray("codec").objects()) {
                        val codecName = codec.str("codec_name")
                        val codecRank = when (codecName) {
                            "avc" -> 0
                            "hevc" -> 1
                            else -> 2
                        }
                        val base = codec.str("base_url")
                        val urls = codec.optJSONArray("url_info").objects().mapNotNull { info ->
                            Web.media(info.str("host") + base + info.str("extra"))
                                .takeIf { it.isNotEmpty() }
                        }.distinct().sortedBy(::mediaRank)
                        val primary = urls.firstOrNull().orEmpty()
                        if (primary.isEmpty()) continue
                        candidates.add(Candidate(protocolRank, formatRank, codecRank,
                            codec.optInt("current_qn", codec.optInt("qn", 0)), codecName,
                            primary, urls.drop(1).firstOrNull().orEmpty()))
                    }
                }
            }
            val best = candidates.sortedWith(compareBy({ it.protocol }, { it.format }, { it.codecRank }))
                .firstOrNull() ?: throw Problem("当前直播暂无可播放的画质流")
            return Tracks(best.primary, "", best.qn, 1920, 1080, best.codecName, best.backup, "",
                isLive = true)
        }
    }
}
