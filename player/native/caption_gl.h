#pragma once
#include <algorithm>
#include "caption.h"
#include "common.h"

// Post-warp, zero-disparity overlays. Caller owns the bound stereo framebuffer.
// A hard subtitle only has a composited source. Keep its padded patch unwarped,
// feathering into the stereo image outside the maximum glyph displacement.
struct CaptionLayers {
    GLuint hard=0,soft=0,soft2d=0;
    ~CaptionLayers(){if(hard)glDeleteProgram(hard);if(soft)glDeleteProgram(soft);if(soft2d)glDeleteProgram(soft2d);}
    static void both(int W,int H,int w,int h,GLuint prog=0,float disparityShift=0.f,bool preserveDstAlpha=false){
        const GLboolean hadBlend=glIsEnabled(GL_BLEND);
        GLint srcRGB=GL_ONE,dstRGB=GL_ZERO,srcA=GL_ONE,dstA=GL_ZERO;
        glGetIntegerv(GL_BLEND_SRC_RGB,&srcRGB);
        glGetIntegerv(GL_BLEND_DST_RGB,&dstRGB);
        glGetIntegerv(GL_BLEND_SRC_ALPHA,&srcA);
        glGetIntegerv(GL_BLEND_DST_ALPHA,&dstA);
        glEnable(GL_BLEND);
        if(preserveDstAlpha)glBlendFuncSeparate(GL_ONE,GL_ONE_MINUS_SRC_ALPHA,GL_ZERO,GL_ONE);
        else glBlendFunc(GL_ONE,GL_ONE_MINUS_SRC_ALPHA);
        GLint shiftLoc=prog?glGetUniformLocation(prog,"shift"):-1;
        for(int i=0;i<2;i++){
            if(shiftLoc>=0)glUniform1f(shiftLoc,i==0?-disparityShift:disparityShift);
            glViewport(i*W+(W-w)/2,(H-h)/2,w,h);
            glDrawArrays(GL_TRIANGLES,0,3);
        }
        glBlendFuncSeparate(srcRGB,dstRGB,srcA,dstA);
        if(hadBlend)glEnable(GL_BLEND);
        else glDisable(GL_BLEND);
    }
    void protect(GLuint movie,const CaptionBox& box,int dw,int dh,float shift,int W,int H,int w,int h,float disparityShift=0.f){
        if(!box||dw<=0||dh<=0)return;
        if(!hard)hard=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D src;
uniform vec4 rect;
uniform float shift;
in vec2 uv;out vec4 color;
void main(){
    vec2 p=vec2(uv.x+shift,1.-uv.y);
    vec2 d=max(rect.xy-p,p-rect.zw);
    float alpha=1.-smoothstep(0.,0.022,max(d.x,d.y));
    color=vec4(texture(src,p).rgb*alpha,alpha);
}
)glsl");
        glUseProgram(hard);
        glActiveTexture(GL_TEXTURE0);glBindTexture(GL_TEXTURE_2D,movie);
        glUniform1i(glGetUniformLocation(hard,"src"),0);
        const float margin=(shift+std::abs(disparityShift))*.5f;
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
        both(W,H,w,h,hard,disparityShift,true);
        if(hadScissor)glScissor(prevBox[0],prevBox[1],prevBox[2],prevBox[3]);
        else glDisable(GL_SCISSOR_TEST);
        glcheck("caption protection");
    }
    void overlay(GLuint layer,const float* transform,int W,int H,int w,int h,float disparityShift=0.f){
        if(!soft)soft=program(R"glsl(#version 300 es
#extension GL_OES_EGL_image_external_essl3 : require
precision highp float;
uniform highp samplerExternalOES layer;
uniform mat4 transform;
uniform float shift;
in vec2 uv;out vec4 color;
void main(){
    color=texture(layer,(transform*vec4(uv,0.,1.)).xy+vec2(shift,0.));
}
)glsl");
        glUseProgram(soft);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_EXTERNAL_OES,layer);
        glUniform1i(glGetUniformLocation(soft,"layer"),0);
        glUniformMatrix4fv(glGetUniformLocation(soft,"transform"),1,GL_FALSE,transform);
        both(W,H,w,h,soft,disparityShift);
        glcheck("subtitle overlay");
    }
    void overlay2D(GLuint layer,const float* transform,int W,int H,int w,int h,float disparityShift=0.f){
        if(!soft2d)soft2d=program(R"glsl(#version 300 es
precision highp float;
uniform highp sampler2D layer;
uniform mat4 transform;
uniform float shift;
in vec2 uv;out vec4 color;
void main(){
    color=texture(layer,(transform*vec4(uv,0.,1.)).xy+vec2(shift,0.));
}
)glsl");
        glUseProgram(soft2d);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D,layer);
        glUniform1i(glGetUniformLocation(soft2d,"layer"),0);
        glUniformMatrix4fv(glGetUniformLocation(soft2d,"transform"),1,GL_FALSE,transform);
        both(W,H,w,h,soft2d,disparityShift);
        glcheck("subtitle overlay2D");
    }
};
