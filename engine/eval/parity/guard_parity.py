"""Swift LLMGuard == server.guard_result. `python guard_parity.py cases OUT.json` writes the cases (LLM replies from
   Experiments/fixtures/guard_cases.json, a small synthetic sample, under several settings + hand-written edge cases);
   `python guard_parity.py check OUT.json SWIFT.json` compares text, distance and listed fixes. Run through
   scripts/prompt_parity.sh."""
import json, os, sys
HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", ".."))
import server

R = [{"from": "吉特哈伯", "to": "GitHub"}, {"from": "Jason", "to": "JSON"}]
EDGE = [  # transcript, reply, result, rules, task
    ("呃 我我我覺得這個 bug 就可以了 那個 我們用 raspberry bi 當作 home server 來測試",
     "<check>raspberry bi -> Raspberry Pi</check>", "我覺得這個問題，我們用 Raspberry Pi 當作 NAS 來測試。", [], "clean"),
    ("那我們今天先講到這裡 then we can go home", "", "我們今天先講到這裡，然後我們就可以回家了。", [], "clean"),
    ("那我們今天先講到這裡 then we can go home", "", "Then we can go home.", [], "translate"),
    ("那我們今天先講到這裡 then we can go home", "", "Then we can go home.", [], "clean_translate"),
    ("幫我開 Jason 檔 吉特哈伯 上面那個", "<check></check>", "幫我開 JSON 檔，GitHub 上面那個。", R, "clean"),
    ("幫我開 Jason 檔 吉特哈伯 上面那個", "<check></check>", "幫我開 JSON 檔案，在 GitHub 上面的那個設定。", R, "clean"),
    ("就是這樣往上上來的一定要怎麼說一定要好好糾錯", "<check></check>", "這樣往上來的，一定要好好糾錯。", [], "clean"),
    ("嗯就注意這裡的時態哈它正看著要用現在進行時正在看著", "<check>看著 -> 看着</check>",
     "就注意這裡的時態哈，它正在看着，要用現在進行時。", [], "clean"),
    ("8 e i g h t 8", "", "8 eight 8", [], "clean"),
    ("", "", "", [], "clean"), ("   ", "", "x", [], "clean"), ("abc", "", "   ", [], "clean"),
    ("I could of finished it yesterday but the meeting ran late", "<check>could of -> could have</check>",
     "I could have finished it yesterday, but the meeting ran late.", [], "clean"),
    ("um so I I think we should uh ship it tomorrow you know", "", "So I think we should ship it tomorrow.", [], "clean"),
    ("会議の議事禄を送ってください えーと 明日までに", "<check>議事禄 -> 議事録</check>", "会議の議事録を明日までに送ってください。", [], "clean"),
    ("先把 Wireshark 的 cap 抓下來再分析", "<check>cap -> pcap (Wireshark)</check>", "先把 Wireshark 的 pcap 抓下來再分析。", [], "clean"),
    ("先把 Wireshark 的 cap 抓下來再分析", "<check>cap -> pcap; 再分析 -> 之後分析</check>", "先把 Wireshark 的 pcap 抓下來。", [], "clean"),
    ("Ｗｉ－Ｆｉ 連不上 ①②", "", "Wi-Fi 連不上。", [], "clean"),
    ("e-mail 跟 o'clock 還有 3.5mm", "", "email 跟 o'clock，還有 3.5 mm 的線材型號規格。", [], "clean"),
    ("他說 go 已經好了 go and see", "<check>go -> 去</check>", "他說 go 已經好了，go and see。", [], "clean"),
    ("thought 想法 thought 是想法", "<check>thought -> 想法</check>", "thought 想法，thought 是想法。", [], "clean"),
    ("這是 A B C 的 x y z", "<check>a b c -> ABC</check>", "這是 ABC 的 XYZ，好嗎？我覺得可以", [], "clean"),
    # numbers written as digits (_num_merge): conversions are not edits, other changes still count
    ("那個裝置連上 Wi-Fi 之後大概十分鐘就斷線了", "<check></check>", "那個裝置連上 Wi-Fi 之後，大概 10 分鐘就斷線了。", [], "clean"),
    ("這個 RTX 四千零九十的 VRAM 設定可能需要調整", "<check></check>", "這個 RTX4090 的 VRAM 設定可能需要調整。", [], "clean"),
    ("這個 RTX四千零九十的設定", "<check></check>", "這個 RTX4090 的設定。", [], "clean"),
    ("訊號大概衰減了百分之五也就是零點二 dB", "<check></check>", "訊號大概衰減了 5%，也就是 0.2 dB。", [], "clean"),
    ("我們三點半開會十二月五號交件", "<check></check>", "我們 3 點半開會，12 月 5 號交件。", [], "clean"),
    ("我們三點五分開會", "<check></check>", "我們 3 點 5 分開會。", [], "clean"),
    ("預算是兩千五百元大概一百二十八 GB", "<check></check>", "預算是 2,500 元，大概 128 GB。", [], "clean"),
    ("一百二跟兩萬五還有一點五萬", "<check></check>", "120 跟 25000，還有 1.5 萬。", [], "clean"),
    ("一億兩千萬跟二零二五年", "<check></check>", "120000000 跟 2025 年。", [], "clean"),
    ("版本三點二點一要更新", "<check></check>", "版本 3.2.1 要更新。", [], "clean"),
    ("這招一石二鳥你不要三心二意", "<check></check>", "這招一石二鳥，你不要三心二意。", [], "clean"),
    ("這招一石二鳥你不要三心二意", "<check></check>", "這招 1 石 2 鳥，你不要 3 心 2 意。", [], "clean"),
    ("等一下我們一起去", "<check></check>", "等 1 下我們 1 起去。", [], "clean"),
    ("大概十分鐘就斷線了", "<check></check>", "大概 15 分鐘就斷線了。", [], "clean"),
    ("大概十分鐘就斷線了然後就重新連上", "<check></check>", "大概 20 分鐘就斷了，之後再連。", [], "clean"),
    ("百分之五十的機率", "<check>百分之五十 -> 50%</check>", "50% 的機率。", [], "clean"),
    ("溫度是三十五度", "<check></check>", "溫度是 35 度。", [], "clean"),
    ("九九九九九九九九九九九九九九九九九九九九億億億億", "<check></check>", "很多。", [], "clean"),
    ("12345678901 萬跟 3 萬", "<check></check>", "12345678901 萬跟三萬", [], "clean"),
    ("十五分に始まる 五パーセント", "<check></check>", "15分に始まる、5%。", [], "clean"),
    ("ten minutes later", "<check></check>", "10 minutes later.", [], "clean"),
    ("第一次一個人一兩天十幾個三四個", "<check></check>", "第一次，一個人，一兩天，十幾個，三四個。", [], "clean"),
    ("０１２３ 十點半 萬一", "<check></check>", "0123，10 點半，萬一。", [], "clean"),
    ("twenty five hundred dollars and two point five percent", "", "$2,500 and 2.5%.", [], "clean"),
    ("about twenty-five minutes or one hundred and five per cent", "", "About 25 minutes or 105%.", [], "clean"),
    ("百分之五十的機率大概十分鐘", "", "50% 的機率，大概 15 分鐘，然後再看看吧好嗎", [], "clean"),
    ("百分之五的機率然後再說", "", "50%的機率，之後再講講看。", [], "clean"),
]


def cases():
    out = []
    real = json.load(open(os.path.join(HERE, "..", "..", "..", "Experiments", "fixtures", "guard_cases.json")))["cases"]
    for n, c in enumerate(real):
        for k, eo, fs in [(3, False, True)] + ([(0, False, True), (2, False, False), (1, True, True)] if n % 3 == 0 else []):
            out.append({"name": f"{c['id']} k={k}{' expected' if eo else ''}{'' if fs else ' nofs'}",
                        "transcript": c["transcript"], "reply": c["reply"], "result": c["result"],
                        "rules": c["rules"], "task": c["task"], "k": k, "expected_only": eo, "false_starts": fs})
    for n, (t, rep, res, rules, task) in enumerate(EDGE):
        for k, eo, fs in ((3, False, True), (0, False, True), (0, True, True), (0, False, False)):
            out.append({"name": f"edge{n} k={k}", "transcript": t, "reply": rep + f"<result>{res}</result>", "result": res,
                        "rules": rules, "task": task, "k": k, "expected_only": eo, "false_starts": fs})
    return out


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        json.dump(cases(), open(sys.argv[2], "w"), ensure_ascii=False)
        sys.exit(0)
    cs = json.load(open(sys.argv[2])); sw = json.load(open(sys.argv[3]))
    assert len(cs) == len(sw), (len(cs), len(sw))
    bad = fired = 0
    for c, s in zip(cs, sw):
        text, info = server.guard_result(c["transcript"], c["reply"], c["result"], c["rules"], c["task"], c["k"],
                                         "expected" if c["expected_only"] else "revert", c["false_starts"])
        fixes = [f"{a} => {b}" for a, b in server.listed_fixes(c["reply"], c["transcript"], c["result"], c["rules"])]
        norms = [[t[0] for t in server._num_merge(server._gtokens(x)[1])] for x in (c["transcript"], c["result"])]
        py = {"text": text, "distance": info["distance"] if info else -1, "fixes": fixes, "norms": norms}
        fired += bool(info)
        if py != s:
            bad += 1
            print(f"MISMATCH {c['name']}:\n  python {py}\n  swift  {s}")
    print(f"{len(cs) - bad}/{len(cs)} guard cases match ({fired} fired)")
    sys.exit(1 if bad else 0)
