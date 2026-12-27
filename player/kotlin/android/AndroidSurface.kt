package dev.pilivr.zipplayer

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.BitmapShader
import android.graphics.Canvas
import android.graphics.LinearGradient
import android.graphics.Matrix
import android.graphics.Paint
import android.graphics.PorterDuff
import android.graphics.PorterDuffXfermode
import android.graphics.RadialGradient
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.media.MediaMetadataRetriever
import android.os.SystemClock
import android.util.LruCache
import android.util.Log
import com.google.zxing.BarcodeFormat
import com.google.zxing.qrcode.QRCodeWriter
import java.util.concurrent.Executors
import java.util.concurrent.RejectedExecutionException

/** Decode and cache files off main. Only the bitmap LRU and repaints run on main. */
internal class Covers(val app: MainActivity) {
    private val pool=Executors.newFixedThreadPool(6)
    private val localPool=Executors.newSingleThreadExecutor()
    private val disk=CoverCache(app.cacheDir.resolve("covers"))
    private val cache=object: LruCache<String,Bitmap>(48*1024*1024) {
        override fun sizeOf(key:String,value:Bitmap)=value.allocationByteCount
    }
    private val jobs=mutableSetOf<String>()
    private val visible=java.util.concurrent.ConcurrentHashMap.newKeySet<String>()
    private val failures=mutableMapOf<String,Long>()
    private var redraw=false
    private var lastScrollAt=0L
    @Volatile private var closed=false

    fun begin(){ visible.clear() }
    fun retry(){ failures.clear() }
    fun noteScroll(){ lastScrollAt=SystemClock.uptimeMillis() }

    fun preload(ref:String) {
        if (ref.isEmpty() || ref == "demo" || ref.startsWith("content://")) return
        if (cache.get(ref) != null) return
        enqueue(ref, false)
    }

    fun get(ref:String):Bitmap? {
        visible.add(ref)
        cache.get(ref)?.let { return it }
        enqueue(ref, ref=="demo" || ref.startsWith("content://"))
        return null
    }

    private fun enqueue(ref:String, file:Boolean) {
        if(closed || ref in jobs || (failures[ref] ?: 0)>SystemClock.uptimeMillis()) return
        jobs.add(ref)
        try {
            (if (file) localPool else pool).execute {
                if(closed) return@execute
                val image=try {
                    if(file) local(ref) else disk.load(ref) { CoverDecoder.decode(it) }
                } catch (e:Exception) {
                    // Do not log URLs, file paths, titles or response contents.
                    Log.i("PiliPlayer","COVER retry local=$file type=${e.javaClass.simpleName}")
                    null
                } catch (_:OutOfMemoryError) { null }
                app.ui.post {
                    if (closed) return@post
                    jobs.remove(ref)
                    if (image!=null) {
                        cache.put(ref,image)
                        failures.remove(ref)
                    } else {
                        if(failures.size>=128) failures.clear()
                        failures[ref]=SystemClock.uptimeMillis()+10_000
                    }
                    if(!redraw && ref in visible && (app.browsing() || app.theaterActive())) {
                        val scrolling = SystemClock.uptimeMillis() - lastScrollAt < 100L
                        redraw=true
                        app.ui.postDelayed({
                            redraw=false
                            if(!closed && (app.browsing() || app.theaterActive()) && app.resumed) app.repaint()
                        }, if (scrolling) 100L else 35L)
                    }
                }
            }
        } catch (_:RejectedExecutionException) {
            jobs.remove(ref)
        }
    }
    private fun local(key:String):Bitmap? {
        val meta=MediaMetadataRetriever()
        try {
            app.library.open(key)?.use {
                if (it.declaredLength>0) meta.setDataSource(it.fileDescriptor,it.startOffset,it.declaredLength)
                else meta.setDataSource(it.fileDescriptor)
                val at=if (key=="demo") 5_000_000L else 9_000_000L
                return meta.getScaledFrameAtTime(at,MediaMetadataRetriever.OPTION_CLOSEST_SYNC,480,270)
            }
        } finally { meta.release() }
        return null
    }
    fun close() {
        closed=true
        pool.shutdownNow()
        localPool.shutdownNow()
        cache.evictAll()
    }
}

internal object CoverDecoder {
    @JvmOverloads
    fun decode(bytes:ByteArray, maxW:Int=480, maxH:Int=270):Bitmap? {
        val opts=BitmapFactory.Options()
        opts.inSampleSize=1
        opts.inJustDecodeBounds=true
        BitmapFactory.decodeByteArray(bytes,0,bytes.size,opts)
        if(opts.outWidth !in 1..12000 || opts.outHeight !in 1..12000) return null
        opts.inJustDecodeBounds=false
        var sample=1
        while(sample<64 && opts.outWidth/(sample*2)>=maxW && opts.outHeight/(sample*2)>=maxH) sample*=2
        opts.inSampleSize=sample
        opts.inPreferredConfig=Bitmap.Config.RGB_565
        return BitmapFactory.decodeByteArray(bytes,0,bytes.size,opts)
    }
}

internal object LoginBitmap {
    fun render(link:String,w:Int,h:Int):Bitmap {
        val bits=QRCodeWriter().encode(link,BarcodeFormat.QR_CODE,w,h)
        val data=IntArray(w*h) { if(bits[it%w,it/w]) 0xff000000.toInt() else -1 }
        return Bitmap.createBitmap(data,w,h,Bitmap.Config.ARGB_8888)
    }
}

internal class AndroidSurface(private val covers:Covers):Surface2D {
    private lateinit var canvas:Canvas
    private val p=Paint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG or Paint.FILTER_BITMAP_FLAG)
    private val box=RectF()
    private val pen=Path()
    private val mat=Matrix()
    private val normal=Typeface.create("sans-serif",Typeface.NORMAL)
    private val heavy=Typeface.create("sans-serif",Typeface.BOLD)
    private var codeFor=""
    private var symbol:Bitmap?=null
    private var background:Bitmap?=null
    private var lightBackground:Bitmap?=null
    private var lightBgKey:String=""
    private val copyPaint=Paint().apply { xfermode=PorterDuffXfermode(PorterDuff.Mode.SRC) }
    private val coverShaders=java.util.WeakHashMap<Bitmap,BitmapShader>()
    // Negative record IDs carry glass geometry in the same commit as the
    // texture. They are stripped before OpenXR hit testing.
    private val lenses=ArrayList<Int>(30)
    private var clipped=false
    override fun lens(b:Box,track:Int):Boolean {
        if(clipped || lenses.size>=40)return false
        lenses.addAll(listOf(-1-track,b.x,b.y,b.r,b.b))
        return true
    }
    override fun clearLenses(){lenses.clear()}
    /** Keep native glass geometry in the same coordinate space as the Canvas. */
    fun scaleLenses(scale:Float,cx:Float,cy:Float) {
        if (scale==1f) return
        for (i in lenses.indices step 5) {
            lenses[i+1]=(cx+(lenses[i+1]-cx)*scale).toInt()
            lenses[i+2]=(cy+(lenses[i+2]-cy)*scale).toInt()
            lenses[i+3]=(cx+(lenses[i+3]-cx)*scale).toInt()
            lenses[i+4]=(cy+(lenses[i+4]-cy)*scale).toInt()
        }
    }
    fun finish(hits:IntArray)=if(lenses.isEmpty())hits else hits+lenses.toIntArray()
    fun frame(c:Canvas, resetCovers: Boolean = true) { canvas=c;if(resetCovers)covers.begin();clearLenses();clipped=false }
    override fun beginList(top:Int,bottom:Int,offset:Int) {
        clipped=true
        canvas.save()
        canvas.clipRect(22,top,1514,bottom)
        canvas.translate(0f,-offset.toFloat())
    }
    override fun endList(){canvas.restore();clipped=false}
    override fun beginClip(b:Box,offsetY:Int) {
        clipped=true
        canvas.save()
        canvas.clipRect(b.x,b.y,b.r,b.b)
        if(offsetY!=0)canvas.translate(0f,-offsetY.toFloat())
    }
    override fun endClip(){canvas.restore();clipped=false}
    fun clearCode() { symbol=null;codeFor="" }
    override fun backdropLight(frame:Box, edgeMode:EdgeMode, fadeStrength:Float) {
        val key="${frame.x},${frame.y},${frame.w},${frame.h},${edgeMode.code},${(fadeStrength*100).toInt()}"
        var cached=lightBackground
        if (cached == null || lightBgKey != key) {
            cached?.recycle()
            cached=Bitmap.createBitmap(1536,1344,Bitmap.Config.ARGB_8888)
            val current=canvas
            canvas=Canvas(cached)
            super.backdropLight(frame, edgeMode, fadeStrength)
            canvas=current
            lightBackground=cached
            lightBgKey=key
        }
        canvas.drawBitmap(cached,0f,0f,copyPaint)
    }
    override fun backdrop(frame:Box) {
        val dark=background ?: Bitmap.createBitmap(1536,1344,Bitmap.Config.ARGB_8888).also {
            val current=canvas
            canvas=Canvas(it)
            super.backdrop(frame)
            canvas=current
            background=it
        }
        canvas.drawBitmap(dark,0f,0f,null)
    }
    private fun rect(b:Box,r:Int) {
        box.set(b.x.toFloat(),b.y.toFloat(),b.r.toFloat(),b.b.toFloat())
        canvas.drawRoundRect(box,r.toFloat(),r.toFloat(),p)
    }
    override fun fill(b:Box,radius:Int,color:Int) {
        p.color=color
        rect(b,radius)
    }
    override fun edge(b:Box,radius:Int,color:Int,stroke:Float) {
        p.style=Paint.Style.STROKE
        p.strokeWidth=stroke
        p.color=color
        rect(b,radius)
        p.style=Paint.Style.FILL
    }
    override fun gradient(b:Box,radius:Int,a:Int,z:Int,horizontal:Boolean) {
        p.color=-1
        p.shader=LinearGradient(b.x.toFloat(),b.y.toFloat(),(if(horizontal) b.r else b.x).toFloat(),
            (if(horizontal) b.y else b.b).toFloat(),a,z,Shader.TileMode.CLAMP)
        rect(b,radius)
        p.shader=null
    }
    override fun glow(b:Box,radius:Int,x:Int,y:Int,spread:Int,color:Int) {
        p.color=-1
        p.shader=RadialGradient(x.toFloat(),y.toFloat(),spread.toFloat(),color,color and 0xffffff,Shader.TileMode.CLAMP)
        rect(b,radius)
        p.shader=null
    }
    override fun path(points:FloatArray,color:Int,stroke:Float) {
        pen.rewind()
        pen.moveTo(points[0],points[1])
        for (i in 2 until points.size step 2) pen.lineTo(points[i],points[i+1])
        if(stroke>0) {
            p.style=Paint.Style.STROKE
            p.strokeCap=Paint.Cap.ROUND
            p.strokeJoin=Paint.Join.ROUND
            p.strokeWidth=stroke
        } else pen.close()
        p.color=color
        canvas.drawPath(pen,p)
        p.style=Paint.Style.FILL
    }
    private fun font(size:Int,bold:Boolean) {
        p.typeface=if (bold) heavy else normal
        p.textSize=size.toFloat()
    }
    override fun text(s:String,x:Float,baseline:Float,size:Int,color:Int,bold:Boolean) {
        font(size,bold)
        p.color=color
        canvas.drawText(s,x,baseline,p)
    }
    override fun measure(s:String,size:Int,bold:Boolean):Float {
        font(size,bold)
        return p.measureText(s)
    }
    override fun photo(ref:String,b:Box,radius:Int):Boolean {
        val bmp=covers.get(ref) ?: return false
        return drawCover(bmp,b,radius)
    }
    override fun preload(ref:String) {
        covers.preload(ref)
    }
    private fun drawCover(bmp:Bitmap,b:Box,radius:Int):Boolean {
        val scale=maxOf(b.w.toFloat()/bmp.width,b.h.toFloat()/bmp.height)
        mat.setScale(scale,scale)
        mat.postTranslate(b.x+(b.w-scale*bmp.width)/2,b.y+(b.h-scale*bmp.height)/2)
        val shader=coverShaders.getOrPut(bmp) { BitmapShader(bmp,Shader.TileMode.CLAMP,Shader.TileMode.CLAMP) }
        shader.setLocalMatrix(mat)
        p.color=-1
        p.shader=shader
        rect(b,radius)
        p.shader=null
        return true
    }
    override fun code(link:String,b:Box) {
        if (codeFor!=link || symbol?.width!=b.w || symbol?.height!=b.h) {
            symbol=LoginBitmap.render(link,b.w,b.h)
            codeFor=link
        }
        symbol?.let {
            box.set(b.x.toFloat(),b.y.toFloat(),b.r.toFloat(),b.b.toFloat())
            canvas.drawBitmap(it,null,box,null)
        }
    }
}


