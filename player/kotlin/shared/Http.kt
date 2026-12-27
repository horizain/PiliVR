package dev.pilivr.zipplayer

import java.io.ByteArrayOutputStream
import java.io.InputStream
import java.net.CookieManager
import java.net.CookiePolicy
import java.net.URI
import java.net.URL
import java.net.URLEncoder
import java.security.MessageDigest
import java.util.Locale
import java.util.zip.GZIPInputStream
import java.util.zip.Inflater
import java.util.zip.InflaterInputStream
import javax.net.ssl.HttpsURLConnection
import org.json.JSONArray
import org.json.JSONObject

interface SessionVault {
    fun read(): String
    fun write(value: String)
}

/** Restrict session headers to first-party API requests. Images and media use separate transports. */
object Web {
    const val USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    const val REFERRER = "https://www.bilibili.com/"
    const val API = "https://api.bilibili.com"
    const val LIVE_API = "https://api.live.bilibili.com"
    const val PASSPORT = "https://passport.bilibili.com/x/passport-login/web/qrcode/"
    private fun allowed(raw: String, ports: List<Int>, vararg domains: String): String {
        val url = when {
            raw.startsWith("//") -> "https:$raw"
            raw.startsWith("http://") -> "https:" + raw.drop(5)
            else -> raw
        }
        val uri = try { URI(url) } catch (_: Exception) { return "" }
        val host = uri.host?.lowercase(Locale.ROOT) ?: return ""
        if (uri.scheme != "https" || uri.userInfo != null || uri.port !in ports) return ""
        return if (domains.any { host == it || host.endsWith(".$it") }) url else ""
    }
    private fun isPublicDomain(host: String): Boolean {
        if (host.isEmpty() || '.' !in host || host.startsWith('.') || host.endsWith('.')) return false
        if (host == "localhost" || host.endsWith(".localhost") || host.endsWith(".local") || host.endsWith(".invalid")) return false
        if (host.startsWith('[') || ':' in host) return false
        if (host.all { it.isDigit() || it == '.' }) return false
        return true
    }
    fun poster(raw: String) = allowed(raw, listOf(-1, 443), "hdslb.com", "biliimg.com", "bilibili.com")
    fun media(raw: String): String {
        val url = when {
            raw.startsWith("//") -> "https:$raw"
            raw.startsWith("http://") -> "https:" + raw.drop(5)
            else -> raw
        }
        val uri = try { URI(url) } catch (_: Exception) { return "" }
        val host = uri.host?.lowercase(Locale.ROOT) ?: return ""
        val port = uri.port
        if (uri.scheme != "https" || uri.userInfo != null) return ""
        if (port != -1 && port !in 1..65535) return ""
        return if (isPublicDomain(host)) url else ""
    }
    // Only accept an HTTPS sign-in address returned by the official QR endpoint.
    // Today's web flow uses account.bilibili.com, older ones used passport.
    fun scan(raw: String): String {
        if (!raw.startsWith("https://")) return ""
        val uri=runCatching { URI(raw) }.getOrNull() ?: return ""
        return if (uri.userInfo==null && (uri.port==-1 || uri.port==443) &&
            uri.host?.lowercase(Locale.ROOT) in setOf("account.bilibili.com","passport.bilibili.com"))
            raw else ""
    }
    fun connect(url: String): HttpsURLConnection {
        val connection = URL(url).openConnection() as HttpsURLConnection
        connection.instanceFollowRedirects = false
        connection.useCaches = false
        connection.connectTimeout = 6500
        connection.readTimeout = 9500
        connection.setRequestProperty("User-Agent", USER_AGENT)
        connection.setRequestProperty("Referer", REFERRER)
        return connection
    }
    fun read(input: InputStream, max: Int): ByteArray = input.use {
        val buffer = ByteArray(16384)
        val out = ByteArrayOutputStream()
        while (true) {
            val n = it.read(buffer)
            if (n < 0) break
            if (Thread.interrupted()) throw InterruptedException()
            if (out.size() + n > max) throw Problem("内容过大，请换一条试试")
            out.write(buffer, 0, n)
        }
        out.toByteArray()
    }
    fun image(raw: String): ByteArray {
        val safe = poster(raw)
        if (safe.isEmpty()) throw Problem("封面不可用")
        val c = connect(safe)
        var ok = false
        return try {
            if (c.responseCode != 200 || c.contentLength > 6_000_000) throw Problem("无法加载封面")
            val data = read(c.inputStream, 6_000_000)
            ok = true
            data
        } finally { if (!ok) c.disconnect() }
    }
    fun encode(s: String): String = URLEncoder.encode(s,"UTF-8").replace("+","%20")
        .replace("*","%2A").replace("%7E","~")
    fun query(params: Map<String, Any>): String = params.entries.joinToString("&") {
        encode(it.key) + "=" + encode(it.value.toString())
    }
}

/** Only for first-party HTTPS responses. RFC 6265 5.2.3 treats the leading
 * dot of an explicit Domain as optional. Android's java.net cookie policy
 * otherwise rejects a parent domain without the dot. Never add a Domain,
 * change host-only cookies, remove flags, or use a redirect as a session. */
internal object FirstParty {
    val origin=URI(Web.PASSPORT+"poll")
    val profile=URI(Web.API+"/x/web-interface/nav")
    val live=URI(Web.LIVE_API+"/")
    fun jar()=CookieManager(null,CookiePolicy.ACCEPT_ORIGINAL_SERVER)
    private val parent=Regex("""(?i)^domain[ \t]*=[ \t]*bilibili\.com$""")
    fun normalize(line:String):String? {
        if('\r' in line||'\n' in line)return null
        val attrs=line.split(';')
        if(attrs.isEmpty()||'=' !in attrs.first())return null
        val fields=attrs.indices.filter{it>0 && attrs[it].substringBefore('=').trim().equals("domain",true)}
        if(fields.isEmpty())return line
        if(fields.size!=1||attrs.first().trimStart().startsWith("__Host-",true))return null
        val position=fields.single()
        val value=attrs[position].substringAfter('=',"").trim().lowercase(Locale.ROOT)
        if(value !in setOf("bilibili.com",".bilibili.com","passport.bilibili.com",".passport.bilibili.com",
                "api.bilibili.com",".api.bilibili.com",
                "live.bilibili.com",".live.bilibili.com","api.live.bilibili.com",".api.live.bilibili.com"))return null
        if(!parent.matches(attrs[position].trim()))return line
        return attrs.mapIndexed{i,v->if(i==position)" Domain=.bilibili.com" else v}.joinToString(";")
    }
    fun receive(manager:CookieManager,uri:URI,headers:List<String>) {
        require(uri.scheme=="https" && uri.host in setOf(origin.host,profile.host,live.host) &&
            uri.userInfo==null && (uri.port==-1 || uri.port==443))
        val safe=headers.mapNotNull(::normalize)
        if(safe.isNotEmpty())manager.put(uri,mapOf("Set-Cookie" to safe))
    }
    fun passport(headers:List<String>):CookieManager {
        if(headers.isEmpty())throw Problem("网站未返回登录状态，请重新扫码",authEvent=AuthEvent.NO_HEADERS)
        val next=jar()
        receive(next,origin,headers)
        if(next.cookieStore.cookies.isEmpty())throw Problem("无法保存本次登录，请重新扫码",authEvent=AuthEvent.DOMAIN_REJECTED)
        if(next.get(profile,emptyMap()).values.flatten().none{it.isNotBlank()})
            throw Problem("账号服务未收到登录状态，请重新扫码",authEvent=AuthEvent.NO_API_SCOPE)
        return next
    }
}

class BiliHttp @JvmOverloads constructor(
    private val vault: SessionVault? = null,
    private val nanoTime: () -> Long = System::nanoTime
) {
    private val mix = intArrayOf(46,47,18,2,53,8,23,32,15,50,10,31,58,3,45,35,
        27,43,5,49,33,9,42,19,29,28,14,39,12,38,41,13)
    private val filtered = Regex("[!'()*]")
    private val configurationLock=Any()
    @Volatile private var wbiState: Pair<Long, String> = -1L to ""
    private var buvidAttemptAt: Long? = null
    private var generation = 0
    private var cookies = FirstParty.jar()

    // Login can replace the jar without changing the QR generation. Capture
    // both under the same short lock as clear(), never across network I/O.
    private class Session(val generation: Int, val jar: CookieManager)
    @Synchronized private fun session() = Session(generation, cookies)
    @Synchronized private fun receive(request: Session, uri: URI, headers: List<String>) {
        if (request.generation == generation && request.jar === cookies)
            FirstParty.receive(cookies, uri, headers)
    }

    init {
        // Only restore response headers issued directly to this installation by passport.
        runCatching {
            val text=vault?.read().orEmpty()
            if (text.isEmpty()) return@runCatching
            val saved = JSONObject(text)
            if (System.currentTimeMillis() < saved.optLong("until")) {
                val list = saved.getJSONArray("headers")
                cookies=FirstParty.passport(List(list.length()) { list.getString(it) })
            } else vault?.write("")
        }
    }
    @Synchronized fun clear() {
        generation++
        cookies = FirstParty.jar()
        wbiState = -1L to ""
        buvidAttemptAt = null
        vault?.write("")
    }
    @Synchronized fun cancelLogin() {
        generation++
        buvidAttemptAt = null
    }
    @Synchronized fun loginGeneration() = generation
    @Synchronized private fun accept(headers: List<String>, attempt: Int) {
        if (attempt != generation) throw InterruptedException()
        val next = FirstParty.passport(headers)
        cookies = next
        buvidAttemptAt = null
        val now = System.currentTimeMillis()
        val max = next.cookieStore.cookies.filter { it.maxAge > 0 }.minOfOrNull { it.maxAge } ?: 0L
        if (max > 0) {
            val ttl = max.coerceAtMost(7L * 86400) * 1000
            vault?.write(JSONObject().put("headers", JSONArray(headers)).put("until", now + ttl).toString())
        } else vault?.write("")
    }

    private fun call(url: String, login: Int = -1, form: Map<String, Any>? = null,
                     request: Session = session()): JSONObject {
        require(url.startsWith(Web.API + "/") || url.startsWith(Web.LIVE_API + "/") || url.startsWith(Web.PASSPORT))
        val c = Web.connect(url)
        val uri = URI(url)
        val firstPartyApi = url.startsWith(Web.API + "/") || url.startsWith(Web.LIVE_API + "/")
        if (firstPartyApi) {
            val requestCookies=synchronized(this){request.jar.get(uri, emptyMap())}
            for ((k, values) in requestCookies) {
                if (values.isNotEmpty()) c.setRequestProperty(k, values.joinToString("; "))
            }
        }
        c.setRequestProperty("Accept", "application/json")
        c.setRequestProperty("Accept-Encoding", "gzip")
        val formBody = form?.let { Web.query(it).toByteArray(Charsets.UTF_8) }
        if (formBody != null) {
            c.requestMethod = "POST"
            c.doOutput = true
            c.setRequestProperty("Content-Type", "application/x-www-form-urlencoded")
            c.setFixedLengthStreamingMode(formBody.size)
        }
        var ok = false
        try {
            if (formBody != null) {
                c.outputStream.use { it.write(formBody) }
            }
            val status = c.responseCode
            if (status != 200) throw Problem("服务暂时不可用  ·  HTTP $status", status)
            val input = if (c.contentEncoding.equals("gzip",true)) GZIPInputStream(c.inputStream) else c.inputStream
            val result = JSONObject(String(Web.read(input, 6_000_000), Charsets.UTF_8))
            ok = true
            val h = c.headerFields.entries.filter { it.key.equals("Set-Cookie", true) }.flatMap { it.value }
            if (login >= 0 && result.optInt("code",-1) == 0 && result.optJSONObject("data")?.optInt("code",-1) == 0) {
                accept(h, login)
            } else if (firstPartyApi && h.isNotEmpty()) {
                receive(request, uri, h)
            }
            return result
        } finally { if (!ok) c.disconnect() }
    }
    private fun cacheWbi(result: JSONObject, now: Long = System.currentTimeMillis() / 1000): String {
        val img = result.optJSONObject("data")?.optJSONObject("wbi_img") ?: return ""
        fun file(k: String) = img.optString(k).substringAfterLast('/').substringBefore('.')
        val src = file("img_url") + file("sub_url")
        if (src.length < 64) return ""
        val mixKey = mix.map { src[it] }.joinToString("")
        val day = (now + 28800) / 86400
        wbiState = day to mixKey
        return mixKey
    }
    @Synchronized private fun hasBuvid(): Boolean =
        cookies.cookieStore.cookies.any { it.name.equals("buvid3", true) && !it.value.isNullOrBlank() }

    private fun ensureBuvid(force: Boolean = false) {
        if (vault == null || hasBuvid()) return
        synchronized(configurationLock) {
            val request = synchronized(this) {
                val now = nanoTime()
                val last = buvidAttemptAt
                if (hasBuvid() || (!force && last != null && now - last < 30_000_000_000L)) return
                buvidAttemptAt = now
                session()
            }
            runCatching {
                val data = call(Web.API + "/x/frontend/finger/spi", request = request)
                    .optJSONObject("data") ?: return@runCatching
                val b3 = data.str("b_3")
                val b4 = data.str("b_4")
                val headers = mutableListOf<String>()
                if (b3.isNotBlank()) headers.add("buvid3=$b3; Domain=.bilibili.com; Path=/")
                if (b4.isNotBlank()) headers.add("buvid4=$b4; Domain=.bilibili.com; Path=/")
                if (headers.isNotEmpty()) receive(request, FirstParty.profile, headers)
            }
        }
    }
    fun nav(): JSONObject {
        val result = call(Web.API + "/x/web-interface/nav")
        val code = result.optInt("code", -1)
        if (code == 0 || code == -101) cacheWbi(result)
        return result
    }
    fun passport(op: String, params: Map<String,Any>, login: Int = -1): JSONObject =
        checked(call(Web.PASSPORT + op + (if (params.isEmpty()) "" else "?" + Web.query(params)),login))
            .getJSONObject("data")

    // Configuration fetches may block on the network, but cancelling login and
    // clearing an account must never wait for a feed request on the UI thread.
    private fun key(now: Long): String {
        val day = (now + 28800) / 86400
        val cached = wbiState
        if (cached.first == day && cached.second.isNotEmpty()) return cached.second
        return synchronized(configurationLock) {
            val current = wbiState
            if (current.first == day && current.second.isNotEmpty()) return@synchronized current.second
            val res = nav()
            val mixKey = cacheWbi(res, now)
            if (mixKey.isEmpty()) {
                val img = res.optJSONObject("data")?.optJSONObject("wbi_img")
                if (img == null) throw Problem("无法取得视频服务配置")
                throw Problem("请稍后刷新视频服务")
            }
            mixKey
        }
    }
    // Use the standard WBI web request format already used by PiliVR.Core.
    private fun signed(params: Map<String,Any>): String {
        val now = System.currentTimeMillis() / 1000
        val names = params.mapValues { it.value.toString().replace(filtered,"") } + ("wts" to now.toString())
        val query = Web.query(names.toSortedMap())
        val digest = MessageDigest.getInstance("MD5").digest((query + key(now)).toByteArray(Charsets.UTF_8))
        return query + "&w_rid=" + digest.joinToString("") { "%02x".format(Locale.ROOT,it.toInt() and 255) }
    }
    private fun checked(result: JSONObject): JSONObject {
        val code = result.optInt("code", -1)
        if (code == 0) return result
        val text = when(code) {
            -101 -> "请先登录 B 站"
            -404, 62002 -> "视频不存在或已下架"
            -403, 62012, 62004 -> "当前账号无权查看此内容"
            -352, -412, -799 -> "服务暂时限制了这次请求，请稍后再试"
            else -> "请求未成功，请稍后重试"
        }
        throw Problem("$text  ·  $code", code)
    }
    fun get(path: String, params: Map<String,Any> = emptyMap(), wbi: Boolean = false): JSONObject {
        if (wbi) ensureBuvid()
        fun raw(): JSONObject {
            val query = if (wbi) signed(params) else Web.query(params)
            return call(Web.API + path + (if (query.isEmpty()) "" else "?$query"))
        }
        val first = raw()
        val code = first.optInt("code", -1)
        if (wbi && (code == -403 || code == -352)) {
            if (code == -352 && !hasBuvid()) ensureBuvid(force = true)
            wbiState = -1L to ""
            return checked(raw())
        }
        return checked(first)
    }
    fun getLive(path: String, params: Map<String,Any>, signed: Boolean = false): JSONObject {
        if (signed) ensureBuvid()
        fun raw(): JSONObject {
            val query = if (signed) signed(params) else Web.query(params)
            return call(Web.LIVE_API + path + (if (query.isEmpty()) "" else "?$query"))
        }
        val first = raw()
        val code = first.optInt("code", -1)
        if (signed && (code == -403 || code == -352)) {
            if (code == -352 && !hasBuvid()) ensureBuvid(force = true)
            wbiState = -1L to ""
            return checked(raw())
        }
        return checked(first)
    }
    fun getBytes(path: String, params: Map<String,Any>, signed: Boolean = false,
                 maxBytes: Int = 4_000_000): ByteArray {
        val query = if (signed) signed(params) else Web.query(params)
        val url = Web.API + path + (if (query.isEmpty()) "" else "?$query")
        val c = Web.connect(url)
        val uri = URI(url)
        val request = session()
        var ok = false
        try {
            val requestCookies = synchronized(this) { request.jar.get(uri, emptyMap()) }
            for ((k, values) in requestCookies) {
                if (values.isNotEmpty()) c.setRequestProperty(k, values.joinToString("; "))
            }
            c.setRequestProperty("Accept-Encoding", "gzip, deflate")
            val status = c.responseCode
            val h = c.headerFields.entries.filter { it.key.equals("Set-Cookie", true) }.flatMap { it.value }
            if (h.isNotEmpty()) receive(request, uri, h)
            if (status != 200) throw Problem("弹幕服务暂时不可用  ·  HTTP $status", status)
            val rawBody = Web.read(c.inputStream, maxBytes)
            ok = true
            val encoding = c.contentEncoding.orEmpty()
            val body = when {
                encoding.equals("gzip", true) || (rawBody.size > 2 &&
                    rawBody[0] == 0x1f.toByte() && rawBody[1] == 0x8b.toByte()) ->
                    GZIPInputStream(rawBody.inputStream()).use { Web.read(it, maxBytes) }
                encoding.equals("deflate", true) ->
                    runCatching { InflaterInputStream(rawBody.inputStream()).use { Web.read(it, maxBytes) } }
                        .getOrElse { InflaterInputStream(rawBody.inputStream(), Inflater(true)).use { Web.read(it, maxBytes) } }
                else -> rawBody
            }
            if (body.firstOrNull() == '{'.code.toByte()) {
                val json = runCatching { JSONObject(String(body, Charsets.UTF_8)) }.getOrNull()
                if (json != null && json.has("code")) checked(json)
            }
            return body
        } finally { if (!ok) c.disconnect() }
    }
    @Synchronized fun csrf(): String =
        cookies.cookieStore.cookies.firstOrNull {
            it.name.equals("bili_jct", true) && !it.value.isNullOrBlank()
        }?.value.orEmpty()
    fun post(path: String, form: Map<String,Any>): JSONObject {
        val token = csrf()
        if (token.isEmpty()) throw Problem("请先登录 B 站", -101)
        val body = if (form.containsKey("csrf")) form else form + ("csrf" to token)
        return checked(call(Web.API + path, form = body))
    }
}
