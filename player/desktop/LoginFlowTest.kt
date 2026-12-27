package dev.pilivr.zipplayer

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.net.URL
import java.net.URLStreamHandler
import java.security.cert.Certificate
import java.util.ArrayDeque
import java.util.concurrent.CountDownLatch
import java.util.concurrent.FutureTask
import java.util.concurrent.TimeUnit
import java.util.zip.GZIPOutputStream
import javax.net.ssl.HttpsURLConnection
import org.json.JSONObject

/** Offline only. The test JVM has no HTTPS transport after this fixture starts.
 * Exercise the actual client and JSON parser with invented responses and an in-memory vault. */
object LoginFlowTest {
    private class Memory : SessionVault {
        private var data=""
        override fun read()=data
        override fun write(value:String){data=value}
    }
    private class Response(val path:String, val body:String, val fields:List<String>, val signedIn:Boolean,
                           val device:Boolean, val beforeRead:()->Unit)
    private val pending=ArrayDeque<Response>()
    private fun reply(path:String, body:String, fields:List<String> = emptyList(), signedIn:Boolean=false,
                      device:Boolean=false, beforeRead:()->Unit={}) {
        pending.add(Response(path,body,fields,signedIn,device,beforeRead))
    }
    private class FixtureConnection(url:URL,val response:Response):HttpsURLConnection(url) {
        override fun connect()=error("network is disabled")
        override fun usingProxy()=false
        override fun disconnect() {}
        override fun getCipherSuite()=error("no real transport")
        override fun getLocalCertificates():Array<Certificate>?=null
        override fun getServerCertificates():Array<Certificate>?=null
        override fun getResponseCode():Int {
            check(!instanceFollowRedirects && !useCaches)
            val value=getRequestProperty("Cookie").orEmpty()
            if(response.device) check("buvid3=fixture" in value && "STALE=" !in value)
            else if(response.signedIn) check("PILI_TEST=" in value && "LOCAL_ONLY=" !in value)
            else check(value.isEmpty())
            return 200
        }
        override fun getInputStream():ByteArrayInputStream {
            response.beforeRead()
            val out=ByteArrayOutputStream()
            GZIPOutputStream(out).use { it.write(response.body.toByteArray()) }
            return ByteArrayInputStream(out.toByteArray())
        }
        override fun getContentEncoding()="gzip"
        override fun getHeaderFields():Map<String?,List<String>> {
            val fields=mutableMapOf<String?,List<String>>(null to listOf("HTTP/1.1 200 OK"))
            if(response.fields.isNotEmpty())fields["sEt-CoOkIe"]=response.fields
            return fields
        }
    }
    private const val generate=Web.PASSPORT+"generate"
    private const val poll=Web.PASSPORT+"poll?qrcode_key=dummy"
    private const val nav=Web.API+"/x/web-interface/nav"
    private const val generated="""{"code":0,"data":{"url":"https://account.bilibili.com/fixture","qrcode_key":"dummy"}}"""
    private const val confirmed="""{"code":0,"data":{"code":0}}"""
    private const val guest="""{"code":-101,"data":{"isLogin":false}}"""
    private const val account="""{"code":0,"data":{"isLogin":true,"mid":1,"uname":"fixture"}}"""
    private const val sample="PILI_TEST=fictional; Secure; HttpOnly; Path=/; Max-Age=1200"
    private const val local="LOCAL_ONLY=fictional; Secure; Path=/; Max-Age=1200"
    private const val spi=Web.API+"/x/frontend/finger/spi"
    private const val probe=Web.API+"/fixture"
    private const val ok="""{"code":0,"data":{}}"""
    private const val device="""{"code":0,"data":{"b_3":"fixture"}}"""
    private const val wbi="""{"code":0,"data":{"wbi_img":{"img_url":"0123456789abcdef0123456789abcdef.png","sub_url":"0123456789abcdef0123456789abcdef.png"}}}"""

    private fun sessionTests() {
        val api=Bili(BiliHttp(Memory()))
        reply(nav,account)
        check(api.member()!=null)
        val likes=Web.API+"/x/web-interface/archive/has/like?aid=42"
        reply(likes,"""{"code":0,"data":1}""")
        check(api.hasLiked(42))
        reply(likes,"""{"code":0,"data":0}""")
        check(!api.hasLiked(42))
        for (failure in listOf(ok, """{"code":-101}""")) {
            reply(likes,failure)
            check(runCatching { api.hasLiked(42) }.exceptionOrNull() is Problem)
        }

        // A monotonic clock may have a negative origin or wrap at Long.MAX_VALUE.
        var nanos=Long.MAX_VALUE-1
        val http=BiliHttp(Memory()) { nanos }
        reply(nav,wbi)
        http.nav()
        reply(spi,ok)
        reply(probe,ok)
        http.get("/fixture",wbi=true)
        nanos+=29_999_999_999L
        reply(probe,ok)
        http.get("/fixture",wbi=true)
        nanos++
        reply(spi,device)
        reply(probe,ok,device=true)
        http.get("/fixture",wbi=true)
        nanos+=60_000_000_000L
        reply(probe,ok,device=true)
        http.get("/fixture",wbi=true)

        // Hold an actual HTTPS fixture in flight. Neither response headers
        // nor the device identifiers in the body may revive a cleared jar.
        for (clear in listOf(true,false)) {
            val h=BiliHttp(Memory()) { 0L }
            val received=CountDownLatch(1)
            val resume=CountDownLatch(1)
            reply(spi,device,listOf("STALE=old; Path=/; Domain=.bilibili.com")) {
                received.countDown()
                check(resume.await(5,TimeUnit.SECONDS))
            }
            reply(nav,wbi)
            reply(probe,ok)
            val task=FutureTask { h.get("/fixture",wbi=true) }
            Thread(task,"fixture-spi").start()
            try {
                check(received.await(5,TimeUnit.SECONDS))
                if (clear) h.clear() else h.cancelLogin()
            } finally {
                resume.countDown()
            }
            task.get(5,TimeUnit.SECONDS)
            reply(spi,device)
            reply(probe,ok,device=true)
            h.get("/fixture",wbi=true)
        }
        check(pending.isEmpty())
        println("PASS like errors, monotonic buvid cooldown and clear/cancel during a device request")
    }

    fun run() {
        URL.setURLStreamHandlerFactory { protocol ->
            if(protocol!="https")null else object:URLStreamHandler(){
                override fun openConnection(url:URL):HttpsURLConnection {
                    val response=pending.removeFirst()
                    if (response.path==probe) {
                        check(url.toExternalForm().substringBefore('?')==probe && url.query.contains("wts="))
                    } else check(url.toExternalForm()==response.path)
                    return FixtureConnection(url,response)
                }
            }
        }
        for(domain in listOf("bilibili.com",".bilibili.com")) {
            val memory=Memory()
            val api=Bili(BiliHttp(memory))
            reply(generate,generated)
            val qr=api.loginCode()
            reply(poll,"""{"code":0,"data":{"code":86101}}""",listOf(local))
            check(api.poll(qr)==LoginStatus.WAITING && memory.read().isEmpty())
            reply(poll,"""{"code":0,"data":{"code":86090}}""")
            check(api.poll(qr)==LoginStatus.SCANNED)
            reply(poll,confirmed,listOf(local,"$sample; Domain=$domain"))
            check(api.poll(qr)==LoginStatus.SUCCESS && memory.read().isNotEmpty())
            reply(nav,guest,signedIn=true)
            check(api.member()==null)
            reply(nav,account,signedIn=true)
            check(api.member()?.id==1L)
            val restored=Bili(BiliHttp(memory))
            reply(nav,account,signedIn=true)
            check(restored.member()?.id==1L)
            val saved=memory.read()
            restored.signOut()
            check(memory.read().isEmpty())
            reply(nav,guest)
            check(restored.member()==null)
            memory.write(JSONObject(saved).put("until",1).toString())
            reply(nav,guest)
            check(Bili(BiliHttp(memory)).member()==null && memory.read().isEmpty())
        }
        println("PASS offline QR client, gzip, multiple headers, account sync, restart, logout and expiry")
        for((fields,event) in listOf(
            emptyList<String>() to AuthEvent.NO_HEADERS,
            listOf("$sample; Domain=unrelated.invalid") to AuthEvent.DOMAIN_REJECTED,
            listOf(local) to AuthEvent.NO_API_SCOPE
        )) {
            val memory=Memory()
            val api=Bili(BiliHttp(memory))
            reply(generate,generated)
            val qr=api.loginCode()
            reply(poll,confirmed,fields)
            val failure=runCatching { api.poll(qr) }.exceptionOrNull()
            check(failure is Problem && failure.authEvent==event && memory.read().isEmpty())
            api.cancelLogin()
            check(api.poll(qr)==LoginStatus.EXPIRED)
        }
        check(pending.isEmpty())
        println("PASS offline QR client, missing headers, rejected domain, no API scope and cancellation")
        sessionTests()
    }
}
