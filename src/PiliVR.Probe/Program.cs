using System.Text;
using PiliVR.Core.Bili;

namespace PiliVR.Probe;

internal static class Program
{
    private static async Task Main(string[] args)
    {
        Console.OutputEncoding = Encoding.UTF8;

        // Optional: set BILI_COOKIE="SESSDATA=...; bili_jct=..." to test logged-in 1080P/4K.
        var cookie = Environment.GetEnvironmentVariable("BILI_COOKIE");
        var bvid = args.Length > 0 ? args[0] : "BV1GJ411x7h7";

        using var client = new BiliClient(cookie);
        var api = new BiliApi(client);

        Console.WriteLine($"== PiliVR.Core probe ({(string.IsNullOrEmpty(cookie) ? "anonymous" : "cookie set")}) ==");

        try
        {
            var view = await api.GetVideoViewAsync(bvid);
            Console.WriteLine($"[view] bvid={view.Bvid} aid={view.Aid} cid={view.Cid} pages={view.Pages?.Count}");
            Console.WriteLine($"       title={view.Title}");
            Console.WriteLine($"       up={view.Owner?.Name} view={view.Stat?.View} duration={view.Duration}s");

            var play = await api.GetPlayUrlAsync(bvid, view.Cid, 80);
            Console.WriteLine($"[playurl] quality={play.Quality} ({PlayUrlSelector.QualityName(play.Quality)}) " +
                              $"accept=[{string.Join(",", play.AcceptQuality ?? new List<int>())}] " +
                              $"dashVideo={play.Dash?.Video?.Count} dashAudio={play.Dash?.Audio?.Count} durl={play.Durl?.Count ?? 0}");
            if (play.Dash?.Video != null)
            {
                foreach (var v in play.Dash.Video)
                    Console.WriteLine($"   video qn={v.Id} {v.Width}x{v.Height}@{(int)(v.FrameRate ?? 0)} codec={v.Codecs} bw={v.Bandwidth}");
            }
            if (play.Dash?.Audio != null)
            {
                foreach (var a in play.Dash.Audio)
                    Console.WriteLine($"   audio id={a.Id} codec={a.Codecs} bw={a.Bandwidth}");
            }

            var sel = PlayUrlSelector.Select(play, 80);
            if (sel != null)
            {
                Console.WriteLine($"[select] qn={sel.Qn} {sel.Video.Width}x{sel.Video.Height} {sel.Video.Codecs} audio={sel.Audio?.Id}");
                Console.WriteLine($"   videoUrl={(sel.VideoUrl ?? "").Split('?')[0]}");
                Console.WriteLine($"   audioUrl={(sel.AudioUrl ?? "").Split('?')[0]}");
            }
            if (play.Durl is { Count: > 0 })
                Console.WriteLine($"[durl] {play.Durl[0].Url.Split('?')[0]} size={play.Durl[0].Size}");
        }
        catch (Exception e)
        {
            Console.WriteLine("[view/playurl] ERROR: " + e.Message);
        }

        try
        {
            var search = await api.SearchVideoAsync("pico 4 ultra", page: 1);
            Console.WriteLine($"[search] numResults={search.NumResults} page={search.Page} items={search.Result?.Count}");
            foreach (var it in (search.Result ?? new List<PiliVR.Core.Bili.Models.SearchVideoItem>()).Take(3))
                Console.WriteLine($"   {it.Bvid} | {it.Title} | {it.Author} | {it.Duration}");
        }
        catch (Exception e)
        {
            Console.WriteLine("[search] ERROR: " + e.Message);
        }

        try
        {
            var pop = await api.GetPopularAsync(page: 1, pageSize: 3);
            Console.WriteLine($"[popular] items={pop.List?.Count}");
            foreach (var it in pop.List ?? new List<PiliVR.Core.Bili.Models.PopularVideoItem>())
                Console.WriteLine($"   {it.Bvid} | {it.Title} | {it.Owner?.Name} | {it.Duration}s");
        }
        catch (Exception e)
        {
            Console.WriteLine("[popular] ERROR: " + e.Message);
        }
    }
}
