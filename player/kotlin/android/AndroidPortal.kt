package dev.pilivr.zipplayer

import android.content.SharedPreferences
import android.graphics.Canvas
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import java.security.KeyStore
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

/** Persist only QR sign-ins belonging to this app. No browser-cookie imports. */
private class Vault(private val prefs: SharedPreferences): SessionVault {
    private val alias="pilivr.account.v1"
    private fun key():SecretKey {
        val store=KeyStore.getInstance("AndroidKeyStore").apply{load(null)}
        val old=store.getKey(alias,null) as? SecretKey
        if(old!=null) return old
        val generator=KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES,"AndroidKeyStore")
        generator.init(KeyGenParameterSpec.Builder(alias, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
            .setBlockModes(KeyProperties.BLOCK_MODE_GCM).setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256).build())
        return generator.generateKey()
    }
    override fun read():String {
        val value=prefs.getString(alias,null) ?: return ""
        return try {
            val bytes=Base64.decode(value,Base64.NO_WRAP)
            val cipher=Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE,key(),GCMParameterSpec(128,bytes,0,12))
            String(cipher.doFinal(bytes,12,bytes.size-12),Charsets.UTF_8)
        } catch (_:Exception) { prefs.edit().remove(alias).apply();"" }
    }
    override fun write(value:String) {
        if(value.isEmpty()) {prefs.edit().remove(alias).apply();return}
        try {
            val cipher=Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.ENCRYPT_MODE,key())
            val iv=cipher.iv
            require(iv.size==12)
            val bytes=iv+cipher.doFinal(value.toByteArray(Charsets.UTF_8))
            prefs.edit().putString(alias,Base64.encodeToString(bytes,Base64.NO_WRAP)).apply()
        } catch (_:Exception) {
            // Unsupported Keystore -> memory only, never a plaintext fallback.
            prefs.edit().remove(alias).apply()
            android.util.Log.i("PiliPlayer","AUTH stage=MEMORY_ONLY code=0")
        }
    }
}

class AndroidPortal(private val app:MainActivity): PortalHost {
    private val pool=Executors.newFixedThreadPool(6)
    private val prefs=app.library.prefs
    private val covers=Covers(app)
    private val surface=AndroidSurface(covers)
    override fun refreshImages() = covers.retry()
    override fun autoCode() = true
    override fun auth(event:AuthEvent,code:Int) {
        android.util.Log.i("PiliPlayer","AUTH stage=${event.name} code=$code")
    }
    private val shelf=Shelf(object:Preferences {
        override fun get(key:String)=prefs.getString("browse.$key","").orEmpty()
        override fun put(key:String,value:String) {prefs.edit().putString("browse.$key",value).apply()}
    })
    val ui=Portal(this,Bili(BiliHttp(Vault(prefs))),shelf)
    fun transport(c:Canvas,view:NowPlaying):IntArray {
        surface.frame(c)
        val scale=kotlin.math.sqrt((view.screenWidth/52f)*(31f/view.screenDistance))
            .coerceIn(.72f,1.18f)
        c.save()
        // Cinema is authored in the 1536x640 transport coordinate system.
        // Keep the scale around its real centre. Using the browse canvas
        // centre here shifted every playback control vertically.
        c.scale(scale,scale,768f,320f)
        val raw=Cinema.draw(surface,view)
        c.restore()
        val out=raw.copyOf()
        for (i in out.indices step 5) {
            val x=768+(out[i+1]-768)*scale
            val y=320+(out[i+2]-320)*scale
            val r=768+(out[i+3]-768)*scale
            val b=320+(out[i+4]-320)*scale
            out[i+1]=x.toInt();out[i+2]=y.toInt();out[i+3]=r.toInt();out[i+4]=b.toInt()
        }
        // The compositor draws selected glass from these records. Apply the
        // transport scale to them as well as to the hit boxes and Canvas.
        surface.scaleLenses(scale,768f,320f)
        return surface.finish(out)
    }
    fun beginFrame() { covers.begin() }
    fun dock(c:Canvas,view:NowPlaying):IntArray {
        surface.frame(c, resetCovers = false)
        val out=Cinema.drawDock(surface,view)
        return surface.finish(out)
    }
    fun playlist(c:Canvas):IntArray {
        surface.frame(c, resetCovers = false)
        val t=ui.theater
        val out=Cinema.drawPlaylist(surface,t.queue,t.currentId,t.playlistScrollY,ui.shelf.edgeMode,
            nightMode=nightMode())
        return surface.finish(out)
    }
    fun sideSettings(c:Canvas,view:NowPlaying):IntArray {
        surface.frame(c, resetCovers = false)
        val out=Cinema.drawSideSettings(surface,view,ui.shelf.edgeMode)
        return surface.finish(out)
    }
    fun draw(c:Canvas):IntArray {
        if (ui.page.qr==null) surface.clearCode()
        surface.frame(c)
        ui.draw(surface)
        return surface.finish(ui.rects())
    }
    fun snapshot():SceneSnapshot = ui.snapshot()
    fun theaterActive():Boolean = ui.theater.active
    fun settingsVisible():Boolean = ui.snapshot().settingsVisible
    fun edgeModeCode():Int = ui.shelf.edgeMode.code
    fun fadeStrength():Float = ui.shelf.fadeStrength
    fun stereoFormatCode():Int = ui.shelf.stereoFormat
    fun audioOffsetMs():Int = ui.shelf.audioOffsetMs
    fun api(): Catalogue = ui.api
    fun playbackRate(): Float = ui.shelf.playbackRate
    fun autoNext(): Boolean = ui.shelf.autoNext
    fun nightMode(): Boolean = ui.shelf.nightMode
    fun passthroughMode(): Boolean = ui.shelf.passthroughMode
    fun danmakuEnabled(): Boolean = ui.shelf.danmakuEnabled
    fun danmakuArea(): Float = ui.shelf.danmakuArea
    fun danmakuConfig(): DanmakuConfig = ui.danmakuConfig()
    fun reportCloudHistory(item: Video?, elapsedMs: Long) = ui.reportCloudHistory(item, elapsedMs)
    fun scrollPlaylist(delta:Int) = ui.scrollPlaylist(delta)
    fun selectTheaterItem(index:Int,stereo:Boolean) = ui.selectTheaterItem(index,stereo)
    fun open() = ui.show(prefs.contains("pilivr.account.v1"))
    fun settings() {if(!ui.resolving&&ui.page.dialog.isEmpty())ui.go(Route.SETTINGS)}
    fun hide() {surface.clearCode();covers.begin();ui.hide()}
    fun close() {
        ui.close()
        surface.clearCode()
        covers.close()
        pool.shutdownNow()
    }
    fun active() = ui.active
    private var scrollAmount=0
    private var scrollFrame=false
    private var lastDirection=0L
    fun scroll(delta:Int){
        if(!app.browsing() || !ui.active)return
        covers.noteScroll()
        scrollAmount=(scrollAmount+delta).coerceIn(-380,380)
        if(scrollFrame)return
        val p=ui.page
        scrollFrame=true
        app.ui.post {
            scrollFrame=false
            val n=scrollAmount
            scrollAmount=0
            if(n!=0 && !app.dead && app.browsing() && ui.page===p && !ui.scroll(n)){
                val now=android.os.SystemClock.uptimeMillis()
                if(now-lastDirection>=260){lastDirection=now;ui.key(if(n<0)8 else 9)}
            }
        }
    }
    fun local(key:String):Video {
        val demo=key==Library.DEMO
        val old=shelf.history.firstOrNull { it.id==key }
        return Video(key,app.library.title(key),if(demo) "PiliVR" else "本地片库",
            duration=if(demo) 12 else old?.duration ?: 0,
            position=if(demo) 0 else prefs.getLong("time.$key",0)/1000,
            folderId=app.library.folderIdOf(key),folderName=app.library.folderNameOf(key))
    }
    override fun files():List<Video> = (app.library.snapshotFiles() + Library.DEMO).map(::local)
    override fun localFolders():List<LocalFolder> =
        app.library.snapshotFolders().map { f -> LocalFolder(f.id,f.name,f.videoIds.size,f.videoIds) }
    override fun options():Options {
        val d=app.display
        val player=app.video
        val current=if (player!=null && player.started && !player.ended && app.failure.isEmpty())
            player.item?.label ?: app.library.title(app.playingKey.orEmpty()) else ""
        val snap=ui.snapshot()
        return Options(app.mode,app.strength,d.eye,d.width,d.distance,(app.rateTenths+5)/10,
            app.virtualTenths,current,player?.network==null && current.isNotEmpty(),app.interpolationEnabled,app.spaceDepth,
            snap.edgeMode,snap.fadeStrength,ui.shelf.stereoFormat,ui.shelf.audioOffsetMs,
            snap.mode==AppMode.THEATER_DUAL,snap.playlistVisible,snap.dockVisible,snap.settingsVisible,
            playbackRate = ui.shelf.playbackRate, autoNext = ui.shelf.autoNext,
            danmakuEnabled = ui.shelf.danmakuEnabled, danmakuArea = ui.shelf.danmakuArea,
            danmakuFontScale = ui.shelf.danmakuFontScale, danmakuAlpha = ui.shelf.danmakuAlpha,
            danmakuSpeed = ui.shelf.danmakuSpeed,
            systemIpdTenths = app.systemTenths, convBias = app.convBiasSteps,
            curvedScreen = app.curvedScreen, headParallax = app.headParallax, decoupledDepth = app.decoupledDepth,
            passthroughMode = ui.shelf.passthroughMode, ldiMode = app.ldiMode,
            contentPreset = app.contentPreset, hudMask = app.hudMaskEnabled, ecoMotion = app.ecoMotion,
            playbackHz = d.playbackHz)
    }
    override fun redraw() {
        if ((app.browsing() || app.theaterActive()) && !app.dead && app.resumed) app.repaint()
    }
    override fun background(task:()->Unit) {
        if(pool.isShutdown)return
        try {
            pool.execute { if(!app.dead) task() }
        } catch (_:RejectedExecutionException) {
            // Activity teardown can race the check above. The task is optional
            // once the portal is closed, so discard it without touching the UI.
        }
    }
    override fun later(ms:Long,task:()->Unit) {
        if(!app.dead) app.ui.postDelayed({if(!app.dead) task()},ms)
    }
    override fun act(action:Action,value:Int)=app.portalAction(action,value)
    override fun start(item:Video,tracks:Tracks?,stereo:Boolean,startMs:Long) {
        app.startFromPage(item,tracks,stereo,startMs)
    }
    fun record(item:Video?,elapsed:Long,length:Long,ended:Boolean) {
        if (item!=null) shelf.record(item,elapsed,length,ended)
    }
    fun searchValue()=ui.page.query
    fun result(text:String) {
        if (ui.active && ui.page.route==Route.SEARCH) {
            ui.type(text)
            if (text.isNotBlank()) ui.search(text)
        }
    }
    fun input(text:String):Boolean {
        if (!ui.active || ui.page.route!=Route.SEARCH || ui.page.dialog.isNotBlank()) return false
        val q=ui.page.query
        when (text) {
            "\n" -> ui.search(q)
            "\b" -> if (q.isNotEmpty()) ui.type(q.take(q.offsetByCodePoints(q.length,-1)))
            else -> ui.type(q+text)
        }
        return true
    }
    fun restart(item:Video,stereo:Boolean) {
        open()
        ui.play(item,stereo,true)
    }
}
