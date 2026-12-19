package dev.pilivr.zipplayer

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.net.URL
import java.net.URLStreamHandler
import java.security.cert.Certificate
import java.util.ArrayDeque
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
    private class Response(val path:String,val body:String,val fields:List<String>,val signedIn:Boolean)
    private val pending=ArrayDeque<Response>()
    private fun reply(path:String,body:String,fields:List<String> = emptyList(),signedIn:Boolean=false) {
        pending.add(Response(path,body,fields,signedIn))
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
            if(response.signedIn) check("PILI_TEST=" in value && "LOCAL_ONLY=" !in value)
            else check(value.isEmpty())
            return 200
        }
        override fun getInputStream():ByteArrayInputStream {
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

    fun run() {
        URL.setURLStreamHandlerFactory { protocol ->
            if(protocol!="https")null else object:URLStreamHandler(){
                override fun openConnection(url:URL):HttpsURLConnection {
                    val response=pending.removeFirst()
                    check(url.toExternalForm()==response.path)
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
    }
}
