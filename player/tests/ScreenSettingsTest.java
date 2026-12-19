package dev.pilivr.zipplayer;

// Pure Java, runs with the existing JDK. No Android runtime or headset required.
public final class ScreenSettingsTest {
    static void check(boolean ok,String message){
        if(!ok)throw new AssertionError(message);
    }
    public static void main(String[] args){
        ScreenSettings screen=new ScreenSettings();
        check(screen.eye==2400&&screen.width==52&&screen.distance==31&&screen.angle()==80,"defaults");
        ScreenSettings before=screen.copy();
        for(int e:ScreenSettings.EYES){
            int idx=(e-1920)/480;
            screen.reset();
            screen.adjust(0,idx-1);
            check(screen.eye==e,"eye resolution");
            check(screen.eye*9%16==0&&screen.eye*5%12==0,"integer film and UI height");
        }
        screen.adjust(0,1);
        check(screen.eye==2880,"maximum eye resolution");
        screen.adjust(0,-8);
        check(screen.eye==1920,"minimum eye resolution");
        for(int i=0;i<100;i++){screen.adjust(1,1);screen.adjust(2,-1);}
        check(screen.width==72&&screen.distance==22&&screen.angle()==117,"largest angle");
        for(int i=0;i<100;i++){screen.adjust(1,-1);screen.adjust(2,1);}
        check(screen.width==32&&screen.distance==50&&screen.angle()==35,"smallest angle");
        for(int row=1;row<=2;row++){
            int low=row==1?32:22,high=row==1?72:50,step=row==1?2:1;
            int prev=low;
            for(int x=-5;x<=1541;x++){
                screen.slide(row,x);
                int value=row==1?screen.width:screen.distance;
                check(value>=low&&value<=high&&(value-low)%step==0,"track range and step");
                check(value==prev||value==prev+step,"track monotonicity");
                check(screen.position(row)>=0&&screen.position(row)<=1,"indicator bounds");
                int u=Math.round(ScreenSettings.TRACK_L+(ScreenSettings.TRACK_R-ScreenSettings.TRACK_L)*screen.position(row));
                screen.slide(row,u);
                check((row==1?screen.width:screen.distance)==value,"indicator round trip");
                prev=value;
            }
            check(prev==high,"full track range");
        }
        check(before.eye==2400&&before.width==52&&before.distance==31,"edit did not mutate saved screen");
        ScreenSettings restored=new ScreenSettings(2880,60,37);
        check(restored.eye==2880&&restored.width==60&&restored.distance==37,"restore");
        ScreenSettings invalid=new ScreenSettings(2560,100,-1);
        check(invalid.eye==2400&&invalid.width==72&&invalid.distance==22,"invalid preferences");
        restored.reset();
        check(restored.eye==2400&&restored.width==52&&restored.distance==31,"reset");
        System.out.println("Screen geometry, controls and restore checks passed.");
    }
}
