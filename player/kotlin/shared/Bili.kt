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
    private var memberId = 0L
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
    override fun feed(r: Request): Feed {
        val page = r.page.coerceAtLeast(1)
        val pg = mapOf("pn" to page, "ps" to pageSize)
        return when (r.route) {
            Route.HOME -> {
                val index = page - 1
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
        val parts = o.optJSONArray("pages").objects().mapIndexedNotNull { i, item ->
            val cid = item.num("cid")
            if (cid > 0) Part(cid, i+1, clean(item.str("part")), item.num("duration")) else null
        }.ifEmpty { listOf(Part(v.cid,1,v.title,v.duration)) }
        val stamp = o.num("pubdate")
        val date = if (stamp > 0) SimpleDateFormat("yyyy.MM.dd", Locale.ROOT).format(Date(stamp*1000)) else ""
        return Info(v, parts, clean(o.str("desc")).take(8000), o.optJSONObject("stat").num("danmaku"),
            date, o.num("aid"), Web.poster(o.optJSONObject("owner").str("face")))
    }
    override fun stream(id: String, cid: Long, quality: Int): Tracks {
        require(idPattern.matches(id) && cid > 0)
        val qn = if (quality in intArrayOf(16,32,64,80)) quality else 80
        val args = mapOf("bvid" to id, "cid" to cid, "qn" to qn,"fnval" to 4048,"fnver" to 0,"fourk" to 0)
        return tracks(data("/x/player/wbi/playurl",args,true), qn)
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
                position = o.num("progress").coerceAtLeast(0))
        }
        // Some responses use a nonstandard edge port as baseUrl and put the HTTPS
        // CDN on 443 in backupUrl. Consider all alternatives belonging to THIS track.
        private fun urls(item: JSONObject): List<String> {
            val values = item.optJSONArray("backupUrl") ?: item.optJSONArray("backup_url")
            val first = item.str("baseUrl").ifBlank { item.str("base_url") }.ifBlank { item.str("url") }
            return (listOf(first) + List(values?.length() ?: 0) { values!!.optString(it) })
                .map(Web::media).filter(String::isNotEmpty).distinct()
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
            val video = dash.optJSONArray("video").objects().filter { it.optInt("id") in 1..80 && url(it).isNotBlank() }
            val levels = video.map { it.optInt("id") }
            val chosen = levels.filter { it <= preferred }.maxOrNull() ?: levels.minOrNull()
                ?: throw Problem("未返回可用画质，请检查账号或视频权限")
            val track = video.filter { it.optInt("id") == chosen }.minBy { item ->
                when (item.str("codecs").substringBefore('.')) {
                    "avc1" -> 0
                    "hev1", "hvc1" -> 1
                    "av01" -> 2
                    else -> 3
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
                audio?.let(::backup).orEmpty())
        }
    }
}
