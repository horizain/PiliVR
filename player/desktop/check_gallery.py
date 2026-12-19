"""Check the offline gallery on this workstation. No external requests allowed."""
from pathlib import Path
from playwright.sync_api import sync_playwright

root=Path(__file__).resolve().parents[1]/"checks"/"v050"
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel="msedge",headless=True)
    page=browser.new_page(viewport={"width":1536,"height":900})
    errors=[]
    page.on("pageerror",lambda e: errors.append(str(e)))
    page.on("request",lambda req: errors.append("External request") if not req.url.startswith(("file:","data:")) else None)
    page.goto((root/"index.html").as_uri())
    page.locator("nav button").first.wait_for()
    size=page.locator("nav button").count()
    assert size>=27
    def check_screen():
        page.wait_for_function("()=>document.querySelector('#screen').complete&&document.querySelector('#screen').naturalWidth===1536")
        assert page.locator("#screen").evaluate("e=>e.naturalHeight===864")
        assert page.evaluate("()=>[...document.querySelectorAll('.hit')].every(el=>{const r=el.getBoundingClientRect();const f=el.parentElement.getBoundingClientRect();return r.width>0&&r.height>0&&r.x>=f.x-1&&r.y>=f.y-1&&r.right<=f.right+1&&r.bottom<=f.bottom+1})")
    def click(title):
        page.locator("figure button[title='"+title+"']").first.click(timeout=3500)
        page.wait_for_function("x=>document.querySelector('h1').textContent===x",arg=title,timeout=2500)
        check_screen()
    for name in ["主题选择","海洋纪录片","主题视频详情","海洋纪录片","推荐首页",
                 "搜索键盘","搜索结果","分集视频详情","选集","分集视频详情","个人中心","扫码登录","个人中心"]:
        click(name)
    for i in range(size):
        link=page.locator("nav button").nth(i)
        link.click()
        page.wait_for_function("i=>document.querySelector('#num').textContent.startsWith(i+' /')",arg=i+1)
        check_screen()
    for width,height in [(1920,1080),(1490,900),(1280,720),(960,690),(390,844)]:
        page.set_viewport_size({"width":width,"height":height})
        check_screen()
        assert page.evaluate("document.documentElement.scrollWidth<=window.innerWidth")
    assert not errors, errors
    print("PASS",size,"offline screens, 13 navigation steps, 5 window sizes, no external requests")
    browser.close()
