#pragma once
#include <algorithm>
#include "caption.h"
#include "common.h"

// Post-warp, zero-disparity overlays. Caller owns the bound stereo framebuffer.
// A hard subtitle only has a composited source. Keep its padded patch unwarped,
// feathering into the stereo image outside the maximum glyph displacement.
struct CaptionLayers {
    GLuint hard=0,soft=0;
    ~CaptionLayers(){if(hard)glDeleteProgram(hard);if(soft)glDeleteProgram(soft);}
    static void both(int W,int H,int w,int h){
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE,GL_ONE_MINUS_SRC_ALPHA);
        for(int i=0;i<2;i++){
            glViewport(i*W+(W-w)/2,(H-h)/2,w,h);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        glDisable(GL_BLEND);
    }
    void protect(GLuint movie,const CaptionBox& box,int dw,int dh,float shift,int W,int H,int w,int h){
        if(!box||dw<=0||dh<=0)return;
        if(!hard)hard=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
uniform vec4 rect;
in vec2 uv;out vec4 color;
void main(){
    vec2 p=vec2(uv.x,1.-uv.y);
    vec2 d=max(rect.xy-p,p-rect.zw);
    float alpha=1.-smoothstep(0.,0.022,max(d.x,d.y));
    color=vec4(texture(src,p).rgb*alpha,alpha);
}
)glsl");
        glUseProgram(hard);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,movie);
        glUniform1i(glGetUniformLocation(hard,"src"),0);
        const float margin=shift*.5f;
        glUniform4f(glGetUniformLocation(hard,"rect"),float(box.left)/dw-margin,
                    float(box.top)/dh,float(box.right)/dw+margin,float(box.bottom)/dh);
        const int y0=std::max(0,int((float(box.top)/dh-.024f)*h));
        const int y1=std::min(h,int((float(box.bottom)/dh+.024f)*h)+1);
        if(y1<=y0)return;
        const GLboolean hadScissor=glIsEnabled(GL_SCISSOR_TEST);
        GLint prevBox[4]{0,0,0,0};
        if(hadScissor)glGetIntegerv(GL_SCISSOR_BOX,prevBox);
        glEnable(GL_SCISSOR_TEST);
        glScissor(0,(H-h)/2+h-y1,2*W,y1-y0);
        both(W,H,w,h);
        if(hadScissor)glScissor(prevBox[0],prevBox[1],prevBox[2],prevBox[3]);
        else glDisable(GL_SCISSOR_TEST);
        glcheck("caption protection");
    }
    void overlay(GLuint layer,const float* transform,int W,int H,int w,int h){
        if(!soft)soft=program(R"glsl(#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform highp samplerExternalOES layer;
uniform mat4 transform;
in vec2 uv;out vec4 color;
void main(){
    color=texture(layer,(transform*vec4(uv,0.,1.)).xy);
}
)glsl");
        glUseProgram(soft);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES,layer);
        glUniform1i(glGetUniformLocation(soft,"layer"),0);
        glUniformMatrix4fv(glGetUniformLocation(soft,"transform"),1,GL_FALSE,transform);
        both(W,H,w,h);
        glcheck("subtitle overlay");
    }
};
