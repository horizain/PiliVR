package dev.pilivr.zipplayer

import com.google.zxing.BarcodeFormat
import com.google.zxing.qrcode.QRCodeWriter
import java.awt.*
import java.awt.geom.Path2D
import java.awt.geom.RoundRectangle2D
import java.awt.image.BufferedImage
import java.io.ByteArrayInputStream
import java.util.concurrent.ConcurrentHashMap
import javax.imageio.ImageIO

/** Geometry, typography, button bounds and routes are supplied by the real shared Kotlin pages. */
class AwtSurface(
    private val images:(String)->BufferedImage?,
    val width:Int=1536,
    val logicalW:Int=1536,
    val logicalH:Int=1344,
    val height:Int=width*logicalH/logicalW
):Surface2D {
    val image=BufferedImage(width,height,BufferedImage.TYPE_INT_ARGB)
    private val g=image.createGraphics()
    private val fonts=hashMapOf<Pair<Int,Boolean>,Font>()
    private val base=resolveCjkFont()
    init {
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING,RenderingHints.VALUE_ANTIALIAS_ON)
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING,RenderingHints.VALUE_TEXT_ANTIALIAS_ON)
        g.setRenderingHint(RenderingHints.KEY_FRACTIONALMETRICS,RenderingHints.VALUE_FRACTIONALMETRICS_ON)
        g.setRenderingHint(RenderingHints.KEY_INTERPOLATION,RenderingHints.VALUE_INTERPOLATION_BICUBIC)
        g.scale(width.toDouble()/logicalW,height.toDouble()/logicalH)
    }
    fun close(){g.dispose()}
    private val clipStack=ArrayDeque<Pair<Shape?,Int>>()
    override fun beginList(top:Int,bottom:Int,offset:Int){
        clipStack.addLast(g.clip to offset)
        g.clipRect(22,top,logicalW-44,bottom-top)
        g.translate(0,-offset)
    }
    override fun endList(){
        val (prev,off)=clipStack.removeLastOrNull() ?: return
        g.translate(0,off)
        g.clip=prev
    }
    override fun beginClip(b:Box,offsetY:Int){
        clipStack.addLast(g.clip to offsetY)
        g.clipRect(b.x,b.y,b.w,b.h)
        if(offsetY!=0)g.translate(0,-offsetY)
    }
    override fun endClip(){
        val (prev,off)=clipStack.removeLastOrNull() ?: return
        if(off!=0)g.translate(0,off)
        g.clip=prev
    }
    companion object {
        private fun resolveCjkFont():Font {
            val env=GraphicsEnvironment.getLocalGraphicsEnvironment().getAvailableFontFamilyNames(java.util.Locale.ENGLISH).toSet()
            val preferred=listOf("Microsoft YaHei","Noto Sans CJK SC","WenQuanYi Micro Hei","PingFang SC",Font.SANS_SERIF)
            for (name in preferred) {
                if (name == Font.SANS_SERIF || name in env) {
                    val f=Font(name,Font.PLAIN,24)
                    if (f.canDisplay('A') && f.canDisplay('0') && f.canDisplay('中')) return f
                }
            }
            return Font(Font.SANS_SERIF,Font.PLAIN,24)
        }
    }
    private fun shape(b:Box,r:Int) = RoundRectangle2D.Double(b.x.toDouble(),b.y.toDouble(),
        b.w.toDouble(),b.h.toDouble(),2.0*r,2.0*r)
    private fun font(size:Int,bold:Boolean) = fonts.getOrPut(size to bold) {
        base.deriveFont(if(bold) Font.BOLD else Font.PLAIN,size.toFloat())
    }
    override fun fill(b:Box,radius:Int,color:Int){
        g.color=Color(color,true)
        g.fill(shape(b,radius))
    }
    override fun edge(b:Box,radius:Int,color:Int,stroke:Float){
        g.color=Color(color,true)
        g.stroke=BasicStroke(stroke)
        g.draw(shape(b,radius))
    }
    override fun gradient(b:Box,radius:Int,a:Int,z:Int,horizontal:Boolean){
        g.paint=GradientPaint(b.x.toFloat(),b.y.toFloat(),Color(a,true),(if(horizontal)b.r else b.x).toFloat(),
            (if(horizontal)b.y else b.b).toFloat(),Color(z,true))
        g.fill(shape(b,radius))
    }
    override fun glow(b:Box,radius:Int,x:Int,y:Int,spread:Int,color:Int) {
        g.paint=RadialGradientPaint(x.toFloat(),y.toFloat(),spread.toFloat(),floatArrayOf(0f,1f),
            arrayOf(Color(color,true),Color(color and 0xffffff,true)))
        g.fill(shape(b,radius))
    }
    override fun path(points:FloatArray,color:Int,stroke:Float){
        val p=Path2D.Float()
        p.moveTo(points[0],points[1])
        for(i in 2 until points.size step 2) p.lineTo(points[i],points[i+1])
        g.color=Color(color,true)
        if(stroke==0f){p.closePath();g.fill(p)}
        else {g.stroke=BasicStroke(stroke,BasicStroke.CAP_ROUND,BasicStroke.JOIN_ROUND);g.draw(p)}
    }
    override fun measure(s:String,size:Int,bold:Boolean):Float =
        font(size,bold).getStringBounds(s,g.fontRenderContext).width.toFloat()
    override fun text(s:String,x:Float,baseline:Float,size:Int,color:Int,bold:Boolean){
        g.font=font(size,bold)
        g.color=Color(color,true)
        g.drawString(s,x,baseline)
    }
    override fun photo(ref:String,b:Box,radius:Int):Boolean {
        val image=images(ref) ?: return false
        val scale=maxOf(b.w.toDouble()/image.width,b.h.toDouble()/image.height)
        val width=kotlin.math.ceil(image.width*scale).toInt()
        val height=kotlin.math.ceil(image.height*scale).toInt()
        val old=g.clip
        g.clip(shape(b,radius))
        g.drawImage(image,b.x+(b.w-width)/2,b.y+(b.h-height)/2,width,height,null)
        g.clip=old
        return true
    }
    override fun code(link:String,b:Box) {
        val bits=QRCodeWriter().encode(link,BarcodeFormat.QR_CODE,b.w,b.h)
        val bmp=BufferedImage(b.w,b.h,BufferedImage.TYPE_INT_RGB)
        for(y in 0 until b.h) for(x in 0 until b.w) bmp.setRGB(x,y,if(bits[x,y])0 else -1)
        g.drawImage(bmp,b.x,b.y,null)
    }
}

class Thumbnails {
    private val cache=ConcurrentHashMap<String,BufferedImage>()
    private val failed=ConcurrentHashMap.newKeySet<String>()
    private val jobs=ConcurrentHashMap.newKeySet<String>()
    @Volatile var offline=false
    init {
        val file=java.io.File("build/demo-thumbnail.png")
        if (file.isFile) cache["demo"]=ImageIO.read(file)
    }

    fun get(ref:String):BufferedImage? = cache[ref]
    fun preload(ref:String) {
        if (offline || ref.isEmpty() || !ref.startsWith("https://") || ref in failed || cache.containsKey(ref)) return
        try {
            val raw=Web.image(ref)
            val img=ByteArrayInputStream(raw).use { data ->
                ImageIO.createImageInputStream(data).use { input ->
                    val codecs=ImageIO.getImageReaders(input)
                    if (!codecs.hasNext()) throw java.io.IOException()
                    val r=codecs.next()
                    try {
                        r.input=input
                        val w=r.getWidth(0)
                        val h=r.getHeight(0)
                        if (w !in 1..12000 || h !in 1..12000) throw java.io.IOException()
                        val sample=maxOf(w/1250,h/880,1)
                        val param=r.defaultReadParam
                        param.setSourceSubsampling(sample,sample,0,0)
                        r.read(0,param)
                    } finally {r.dispose()}
                }
            }
            if(cache.size>48) cache.keys.firstOrNull()?.let { cache.remove(it) }
            cache[ref]=img
        } catch(_:Exception){failed.add(ref)}
    }
    fun load(ref:String,host:PortalHost):BufferedImage? {
        get(ref)?.let {return it}
        if(!offline && ref.startsWith("https://") && ref !in failed && jobs.add(ref)) host.background {
            preload(ref)
            jobs.remove(ref)
            host.later(0) {host.redraw()}
        }
        return null
    }
}
