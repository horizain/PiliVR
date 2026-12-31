// Exercise both compiled material shaders directly. The photo-guided filter
// would otherwise change the ordering we want to move across zero by 0.001.
namespace {
void testRidgeMaterial(){
    constexpr int w=64,h=32,cx=w/2,cy=h/2,at=cy*w+cx;
    constexpr float tip=.60f;
    DisparityGpu gpu;
    require(gpu.init() && gpu.pSurfaceHistory && gpu.pCameraHistory,"ridge material programs");
    const GLuint map=cameraMap(w,h);
    GLuint buf[5]{};
    glGenBuffers(5,buf);
    for(int i=0;i<5;i++){
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buf[i]);
        glBufferData(GL_SHADER_STORAGE_BUFFER,w*h*(i==2||i==3?16:4),nullptr,GL_DYNAMIC_DRAW);
    }
    std::vector<float> z(w*h);
    std::vector<uint8_t> image(w*h*4,255);
    enum Fixture { PaleCore, OtherHue, Gradient, Diagonal, Order, Alternate };
    auto sample=[&](Fixture test,int slope,int dir,int side,int milli){
        for(int i=0;i<w*h;i++){
            int t=(i/w-cy)*dir,x=i%w-cx;
            bool arm=t>=0 && (x==t*slope || (test==Diagonal && x==t*side));
            bool core=t>=5 && t<10 && std::abs(x)<13;
            bool ink=arm || core;
            int g=ink?132:80;
            z[i]=core?.86f:arm?tip:.46f;
            if((test==Order || test==Alternate || test==Diagonal) && t==0 && x*side>=1 && x*side<=3){
                int k=x*side;
                z[i]=k==2?tip-.001f*milli:tip;
                if(test==Alternate && k==3){g=84;z[i]=tip-.020f;}
            }
            if(ink && test==Gradient)g+=std::min(t,5)*11;
            if(core && test==PaleCore)g=187; // t > 2 on the tip's colour axis
            // Rec.709 luma of the red material is within a level of 132.
            bool red=ink && t>=3 && (test==OtherHue || test==Diagonal);
            image[4*i]=uint8_t(red?182:g);
            image[4*i+1]=uint8_t(red?120:g);
            image[4*i+2]=uint8_t(red?105:g);
        }
        glActiveTexture(GL_TEXTURE0);
        GLuint rgb=createTexture2D(w,h,GL_RGBA8,GL_RGBA,GL_UNSIGNED_BYTE,image.data());
        glBindTexture(GL_TEXTURE_2D,rgb);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER,buf[0]);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER,0,z.size()*sizeof(float),z.data());
        auto get=[&](int binding,int index){
            glBindBuffer(GL_SHADER_STORAGE_BUFFER,buf[binding]);
            const void* data=glMapBufferRange(GL_SHADER_STORAGE_BUFFER,index*sizeof(float),
                                               sizeof(float),GL_MAP_READ_BIT);
            require(data!=nullptr,"ridge readback");
            float value=*static_cast<const float*>(data);
            require(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER)==GL_TRUE,"ridge read");
            return value;
        };
        float ref=0;
        for(int direct=0;direct<2;direct++){
            glUseProgram(direct?gpu.pCameraHistory:gpu.pSurfaceHistory);
            glUniform2i(0,w,h);
            glUniform1i(1,0);
            glUniform1i(2,0);
            for(int j=0;j<5;j++)glBindBufferBase(GL_SHADER_STORAGE_BUFFER,j,buf[j==1?0:j]);
            if(direct)glBindImageTexture(0,map,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
            glDispatchCompute(w/64,h,1);
            glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT|GL_SHADER_STORAGE_BARRIER_BIT);
            float v=get(3,4*at);
            if(!direct)ref=v;
            else require(v==ref && v==get(4,at),"material variants disagree");
        }
        checkGl("ridge material");
        glDeleteTextures(1,&rgb);
        return ref-tip;
    };
    float lift=1.f,leak=0.f,worst=0.f;
    for(int dir:{-1,1}){
        for(int slope:{-1,0,1}){
            for(auto kind:{PaleCore,Gradient})lift=std::min(lift,sample(kind,slope,dir,1,0));
            leak=std::max(leak,sample(OtherHue,slope,dir,1,0));
        }
        for(int side:{-1,1}){
            leak=std::max(leak,sample(Diagonal,0,dir,side,1));
            for(auto kind:{Order,Alternate}){
                float prev=0;
                for(int i=-3;i<=28;i++){
                    float value=sample(kind,0,dir,side,i);
                    if(kind==Order && i<=0)leak=std::max(leak,value);
                    if(i>=25)lift=std::min(lift,value);
                    if(i>-3)worst=std::max(worst,std::abs(value-prev));
                    prev=value;
                }
            }
        }
    }
    glBindImageTexture(0,0,0,GL_FALSE,0,GL_WRITE_ONLY,GL_RGBA16F);
    glDeleteTextures(1,&map);
    glDeleteBuffers(5,buf);
    std::printf("[Surface] material lift %.5f, leak %.5f, ordering step %.5f\n",lift,leak,worst);
    require(lift>.16f && leak<.02f,"unequal material or detached ridge");
    require(worst<.10f,"ridge changes abruptly at an ordering tie");
}

}  // namespace
