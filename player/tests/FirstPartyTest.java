package dev.pilivr.zipplayer;

import java.net.CookieManager;
import java.net.URI;
import java.util.Collections;
import java.util.List;

/** Offline protocol tests. All test values are invented. No network or vault. */
public final class FirstPartyTest {
    private static void check(boolean ok){if(!ok)throw new AssertionError("scope assertion failed");}
    private static boolean sent(CookieManager manager,URI uri)throws Exception{
        for(List<String> headers:manager.get(uri,Collections.<String,List<String>>emptyMap()).values())
            for(String h:headers)if(h.contains("PILI_TEST="))return true;
        return false;
    }
    public static void main(String[] args)throws Exception{
        FirstParty rules=FirstParty.INSTANCE;
        URI origin=rules.getOrigin(), profile=rules.getProfile();
        String test="PILI_TEST=fixture; Path=/; Secure; HttpOnly; SameSite=None; Max-Age=1200";
        CookieManager old=rules.jar();
        old.put(origin,Collections.singletonMap("Set-Cookie",Collections.singletonList(test+"; Domain=bilibili.com")));
        System.out.println("PASS Android legacy bare parent accepted="+sent(old,profile));
        for(String domain:new String[]{"bilibili.com",".bilibili.com","BILIBILI.COM"}){
            String raw=test+"; Domain="+domain;
            CookieManager m=rules.passport(Collections.singletonList(raw));
            check(sent(m,profile));
            check(!sent(m,URI.create("http://api.bilibili.com/x/web-interface/nav")));
            check(!sent(m,URI.create("https://api.bilibili.com.invalid/")));
            check(!sent(m,URI.create("https://i0.hdslb.com/")));
            check(!sent(m,URI.create("https://example.invalid/")));
            check(rules.normalize(raw).contains("Secure; HttpOnly; SameSite=None; Max-Age=1200"));
        }
        System.out.println("PASS Android explicit parent with and without dot, flags intact, secure API scope");
        for(String raw:new String[]{test,test+"; Domain=passport.bilibili.com",test+"; Domain=example.invalid",
              test+"; Domain=api.bilibili.com",test+"; Domain=com",test+"; Domain=.com",
              test+"; Domain=bilibili.com; Domain=.example.invalid",test+"; Domain=bilibili.com.invalid",
              test.replace("1200","0")+"; Domain=bilibili.com",
              test.replace("Path=/","Path=/passport")+"; Domain=bilibili.com"}){
            CookieManager m=rules.jar();
            rules.receive(m,origin,Collections.singletonList(raw));
            check(!sent(m,profile));
        }
        System.out.println("PASS Android host-only, sibling, foreign, duplicate, expired and path-scoped isolation");
        boolean blocked=false;
        try{rules.receive(rules.jar(),URI.create("https://invalid.example/"),Collections.singletonList(test));}
        catch(IllegalArgumentException correct){blocked=true;}
        check(blocked);
        System.out.println("PASS Android rejected foreign origin");
    }
}
