"""Create an instrumented 1x camera build tree. Never writes to production files.

Use the same native build flags and assets as the candidate. This copy has
no pixel readbacks, no forced waits and no changes to scheduling or optics.
"""
from pathlib import Path
import argparse
import shutil

ROOT = Path(__file__).resolve().parents[1]


def instrument(destination):
    src = ROOT / "native"
    dest = Path(destination).resolve() / "native"
    if dest == src or src in dest.parents or dest.exists():
        raise ValueError("Choose a new measurement directory outside native")
    shutil.copytree(src, dest)
    shutil.copy(ROOT / "tests/CameraTiming.h", dest)

    def replace(file, old, new):
        path = dest / file
        text = path.read_text()
        if text.count(old) != 1:
            raise ValueError(f"Check measurement hook in {file}: {old}")
        path.write_text(text.replace(old, new))

    def after(file, key, code):
        replace(file, key, key + "\n" + code)

    def before(file, key, code):
        replace(file, key, code + "\n" + key)

    before("player.cpp", '#include "theater.h"', '#include "common.h"\n#include "CameraTiming.h"')
    video = "video.h"
    layers = "camera_layers.h"
    backend = "depth_backend.h"
    queue = "async_depth.h"
    after(video, "struct Movie {", "    CameraTiming timer;")
    before(video, "        const bool gpuOk = (!surface || direct) && disparityGpu.run(zip.smooth.data(),", """
        if(direct && !interpolation)timer.start(renderPts);""")
    replace(video, "cameraLayers.prepare(cameraSource,false,pzip.rgba)",
            "cameraLayers.prepare(cameraSource,timer,false,pzip.rgba)")
    replace(video, "cameraLayers.prepare(sample,true)", "cameraLayers.prepare(sample,timer,true)")
    replace(layers, "bool prepare(const CameraInput& frame,bool midpoint=false,",
            "bool prepare(const CameraInput& frame,CameraTiming& timer,bool midpoint=false,")
    after(layers, "        if(!available(frame) || (midpoint && !reserveMidpoint())){reset();return false;}", "        timer.point(1);")
    # The continuous projection returns before the matte, registration and
    # fill passes. End the layer interval here. Leave the two skipped scopes
    # unreported rather than counting them as zero-duration GPU work.
    after(layers, "            warp.prepare(frame,elapsed,midpoint,guide);", "            timer.point(2);")
    after(layers, "        store(front,W,H);", "        timer.point(2);")
    after(layers, "        store(observations[slot],bg.w,bg.h);", "        timer.point(3);")
    after(layers, "        fill();", "        timer.point(4);")
    after(video, "           cameraLayers.matches(source,depthTex,captured->depthVersion)){", "            timer.point(5);")
    before(video, "        const bool protectedText=cameraLayers.draw(sharpened?", "        timer.point(6);")
    after(video, "pose.clampedHpX(),pose.hpRawY,edgeMode,fadeStrength,text);", "        timer.point(7);")
    after(video, "                           nullptr,0,bgColor,bgGeom);", "                    timer.cancel();")

    # Sequence resets on seek. The capture time, generation and PTS must
    # stay attached to the ticket, including when the mailbox overwrites it.
    after(backend, "    void loadModel(int width,int height){", """
        LOGI("PROBE modelStart t=%lld w=%d h=%d",CameraTiming::tick(),width,height);""")
    before(backend, '        LOGI("DEPTH async model ready ', """
        LOGI("PROBE modelReady t=%lld qnn=%d",CameraTiming::tick(),int(model->usingQnn));""")
    before(queue, "                backend.process(job);", """
                const long long jobStart=CameraTiming::tick();""")
    after(queue, "                backend.process(job);", """
                if(job.sequence<=90)LOGI("PROBE complete t=%lld start=%lld cap=%lld gen=%llu seq=%llu pts=%lld ok=%d current=%d infer=%.3f",
                    CameraTiming::tick(),jobStart,(long long)job.capturedNs,(unsigned long long)job.generation,
                    (unsigned long long)job.sequence,(long long)job.pts,int(job.ok),
                    int(job.generation==generation.load()),job.callMs);""")
    after(queue, "            auto old=pending.exchange(&s);", """
            if(old && old->packet.sequence<=90)LOGI("PROBE replaced t=%lld gen=%llu seq=%llu cap=%lld",
                CameraTiming::tick(),(unsigned long long)old->packet.generation,
                (unsigned long long)old->packet.sequence,(long long)old->packet.capturedNs);""")
    after(queue, "        const auto selectTime=ns(Clock::now());", """
        const bool trace=timeline.sequence<90;
        if(trace && !timeline.sequence)LOGI("PROBE firstCapture t=%lld pts=%lld",(long long)ns(started),(long long)pts);""")
    before(queue, "            if(result==DepthQueue::Submitted::Dropped) ++stats.dropped;", """
            if(trace)LOGI("PROBE input t=%lld cap=%lld gen=%llu seq=%llu pts=%lld result=%d cut=%d",
                (long long)submitted.submittedNs,(long long)submitted.capturedNs,(unsigned long long)submitted.generation,
                (unsigned long long)submitted.sequence,(long long)pts,int(result),int(cutBeforeSubmit));""")
    after(queue, "        }else if(anchor.ok && (!binding || binding->output)) ++stats.expired;", """
        if(trace)LOGI("PROBE select t=%lld pts=%lld wantGen=%llu wantSeq=%llu cap=%lld gotGen=%llu gotSeq=%llu gotPts=%lld gotCap=%lld fresh=%d ok=%d match=%d weight=%.2f",
            (long long)selectTime,(long long)outputPts,(unsigned long long)(binding?binding->output.generation:0),
            (unsigned long long)(binding?binding->output.sequence:0),(long long)(binding?binding->output.capturedNs:0),
            (unsigned long long)anchor.generation,(unsigned long long)anchor.sequence,(long long)anchor.pts,
            (long long)anchor.capturedNs,int(anchorFresh),int(anchor.ok),int(match),double(weight));""")
    before(video, "        const bool gpuTemporal=confidence>0 && shift>0.f && disparityGpu.init()", """
        const bool earlyCamera=depthStream.timeline.sequence<=90;
        const auto beforeGPU=CameraTiming::tick();""")
    after(video, "        const bool noDepth=confidence<=0.f || !zip.history;", """
        if(earlyCamera)LOGI("PROBE depth t=%lld gpuStart=%lld gpuReady=%d pts=%lld cap=%lld match=%d staged=%d bound=%d pairGap=%d cut=%d confidence=%.2f history=%d flat=%d",
            CameraTiming::tick(),beforeGPU,int(gpuTemporal),(long long)renderPts,CameraTiming::tick(pending.outputStarted),
            int(depthStream.match),int(staged),int(pending.boundDepth),int(pending.pairGap),int(cut),double(confidence),int(zip.history),int(noDepth));""")
    before(video, "        const bool mono=zip.isDa2 && !app.depthLayout()", """
        const auto allocStart=CameraTiming::tick();""")
    after(video, "        if(!direct)cameraLayers.reset();", """
        if(earlyCamera)LOGI("PROBE renderer t=%lld start=%lld pts=%lld direct=%d",
            CameraTiming::tick(),allocStart,(long long)renderPts,int(direct));""")
    before(video, "                    draw2d(frame,renderTarget.rgbTex,", """
                    const int priorCamera=cameraFrames;
                    const auto drawStart=CameraTiming::tick();""")
    after(video, "                    if(!publish(frame,slot,stream,mode,strength,renderTarget.ptsNs,count,outputStarted,epoch,kind))break;", """
                    if(count<=90)LOGI("PROBE publish t=%lld drawStart=%lld cap=%lld id=%llu pts=%lld actualFlat=%d camera=%d redraw=%d epoch=%d",
                        CameraTiming::tick(),drawStart,CameraTiming::tick(outputStarted),(unsigned long long)count,
                        (long long)renderTarget.ptsNs,int(flat),int(cameraFrames>priorCamera),int(redrawn),epoch);""")
    after("theater.h", "        if(delivery.record(f.id,f.stream,f.epoch,f.kind,when,period)){", """
            if(f.id<=90)LOGI("PROBE xrEnd t=%lld cap=%lld id=%llu pts=%lld epoch=%d",
                CameraTiming::tick(),CameraTiming::tick(f.latchedAt),(unsigned long long)f.id,(long long)f.timestamp,f.epoch);""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    instrument(parser.parse_args().directory)
