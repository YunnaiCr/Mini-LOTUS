"""成员 D 评测集到位前的内置电商评论开发评测集（80 条，Schema 与 ``run_experiments.py`` 对齐）。

设计目的：
    * 成员 D 尚未交付 500–1000 条正式评测集时，成员 C 可用本模块在本地 RTX 4070 GPU 上
      直接验证 ``RerankerScorer`` / ``SmallLLMScorer``、双阈值校准与权衡曲线绘图；
    * 包含 4 类代表性样本：
      1. 明显负面评论（含质量、崩溃、退款、物流等）
      2. 明显正面评论
      3. 难例正面（含否定词如 "no issues / not bad / zero bugs" —— 容易误导简单关键词规则）
      4. 难例负面（委婉吐槽、先扬后抑、局部缺陷、反讽 —— 最需要路由给大模型复核）

列名完全对齐 ``run_experiments.py``：
    ``parent_asin``, ``main_category``, ``store``, ``categories``, ``review_text``, ``sentiment``
    （其中 ``sentiment`` 取值 ``"negative"`` / ``"positive"``，对应默认谓词
    ``"这条评论是否在表达负面评价（对商品或服务的整体不满）"``）。
"""

from __future__ import annotations

from typing import Any

__all__ = ["DEFAULT_PREDICATE", "get_builtin_eval_rows"]

DEFAULT_PREDICATE = "这条评论是否在表达负面评价（对商品或服务的整体不满）"

# (parent_asin, main_category, store, categories, review_text, sentiment)
_RAW_SAMPLES: tuple[tuple[str, str, str, str, str, str], ...] = (
    # ---- A. 明显负面（英文，20 条）----
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "Terrible port. It crashes every ten minutes and corrupted my save file. Complete waste of money.", "negative"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "Awful experience from start to finish. Unplayable frame drops even on a high-end PC, requested a refund.", "negative"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "The left joystick started drifting after three days. Cheap plastic and defective build quality.", "negative"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "Stopped working completely within two weeks. Customer support ignored my emails. Do not buy this garbage.", "negative"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "Worst headset I have ever owned. The microphone is broken out of the box and the audio crackles non-stop.", "negative"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "Extremely uncomfortable and the headband snapped in half during normal use. Returned immediately.", "negative"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "Boring repetitive missions, lifeless world, and greedy microtransactions everywhere. Huge disappointment.", "negative"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "The disc arrived cracked and the case was smashed. Horrible packaging and zero quality control.", "negative"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Half the RGB LEDs died in the first month and the spacebar gets stuck constantly. Total junk.", "negative"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Useless wireless dongle disconnects every five minutes. Overpriced trash that ruined my ranked matches.", "negative"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "Battery drains from 100% to 0% in forty minutes and the screen has five dead pixels. Avoid this scam.", "negative"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "Package was delayed by two weeks and arrived missing the charging cable. Very disappointed with this seller.", "negative"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "Online servers are completely broken and matchmaking fails every single time. Unacceptable for a full-price game.", "negative"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "Same recycled roster as last year with even worse physics bugs. Pure cash grab.", "negative"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "Double-clicking issue right out of the box and the scroll wheel rattles loudly. Terrible mouse.", "negative"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "The sensor spins out whenever I flick quickly. Completely unusable for FPS games, returning it today.", "negative"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "剧情敷衍，优化稀烂，掉帧卡顿严重到根本没法玩，已经申请退款。", "negative"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "手柄用了一周左摇杆就漂移，按键松动还有毛刺，做工太差了，非常失望。", "negative"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "快递慢得离谱等了十天，收到后耳机右耳还没声音，客服推诿不处理，避雷！", "negative"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "键盘延迟高而且经常断连，完全对不起这个价格，体验很差。", "negative"),

    # ---- B. 明显正面（英文 + 中文，20 条）----
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "An absolute masterpiece! Deep storyline, gorgeous soundtrack, and smooth 120fps performance throughout.", "positive"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "Best RPG I have played in years. Already put 80 hours into it and still discovering new quests. Highly recommend!", "positive"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "Super responsive triggers, comfortable grip, and incredible battery life. Works flawlessly on PC and Switch.", "positive"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "Great controller for the price! Hall effect sticks feel silky smooth and pairing took two seconds.", "positive"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "Crystal clear surround sound and very plush ear cushions. I can wear this headset for six hours happily.", "positive"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "Excellent microphone clarity according to my teammates. Fast delivery and sturdy carrying case included.", "positive"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "Thrilling combat system and memorable boss fights. Worth every penny, I loved every minute of it.", "positive"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "Arrived on time in sealed condition. Runs smoothly and the co-op mode with friends is super fun!", "positive"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Tactile switches sound amazing and the aluminum frame feels rock solid. Best mechanical keyboard I own.", "positive"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Very happy with this purchase. Clean layout, bright customizable lighting, and reliable wireless connection.", "positive"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "Vibrant OLED display and ergonomic buttons. Brings back all my favorite childhood classics effortlessly.", "positive"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "Fantastic travel companion! Boots fast, runs smoothly, and holds a charge for the entire flight.", "positive"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "Career mode got a massive upgrade this year. Realistic animations and super addictive gameplay.", "positive"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "My kids and I play this every weekend. Easy to pick up and tons of fun together!", "positive"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "Featherlight weight with pinpoint sensor accuracy. My aim instantly improved, awesome gaming mouse.", "positive"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "Perfect shape for claw grip and crisp clicks. Great value and super fast shipping.", "positive"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "画面精致，剧情沉浸感拉满，玩了五十小时依然上头，强烈推荐给所有玩家！", "positive"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "霍尔摇杆手感丝滑，续航持久，连电脑即插即用，非常满意的一次购物。", "positive"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "音质通透，佩戴轻盈不夹头，物流隔天就到了，性价比超赞。", "positive"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "轴体声音很好听，做工扎实，灯光效果漂亮，好评！", "positive"),

    # ---- C. 难例正面（含负面词/转折但整体满意，20 条）----
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "I was worried by some negative reviews about crashes, but I have had zero issues after 40 hours. Runs great.", "positive"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "Not bad at all! The opening tutorial is a tiny bit slow, yet the rest of the campaign is brilliant.", "positive"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "Bought this to replace my broken official controller and it actually feels better than the original.", "positive"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "No drift, no lag, no disconnect issues so far. Honestly pleasantly surprised at this price point.", "positive"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "My previous headset was terrible, so upgrading to this felt like night and day. Very satisfied.", "positive"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "The box looked slightly scuffed from shipping, but the headset itself is spotless and sounds terrific.", "positive"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "Combat can be punishingly difficult at first, which almost made me quit, but mastering it is hugely rewarding.", "positive"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "Doesn't reinvent the wheel, still a very enjoyable weekend action game with zero game-breaking bugs.", "positive"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Software setup took five minutes to figure out; once configured, typing and gaming on it is a joy.", "positive"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Not the cheapest keyboard around, yet the build quality easily justifies the cost.", "positive"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "I rarely write reviews because most gadgets disappoint me, but this little console exceeded every expectation.", "positive"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "Minor fan noise under heavy load, barely noticeable with audio on. Overall a solid device I use daily.", "positive"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "Menus are slightly cluttered, however on-field gameplay is the smoothest in the franchise.", "positive"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "Never encountered the refund-worthy bugs others complained about. Works reliably on my console.", "positive"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "Zero double-clicking after six months of heavy use. Definitely not a waste of money.", "positive"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "Took a couple days to adjust to the ultra-light weight, now I can't go back to heavier mice.", "positive"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "本来担心像网上说的那样卡顿，实际玩下来非常流畅，没有任何恶性 bug，挺惊喜的。", "positive"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "虽然价格不算便宜，但手感和品控完全值回票价，用来替换之前坏掉的手柄刚刚好。", "positive"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "包装盒有一点压痕，不过耳机本身完好无损，降噪和音质都很能打，总体满意。", "positive"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "驱动界面稍微有点难懂，花几分钟调好之后用起来顺手极了，没有断连问题。", "positive"),

    # ---- D. 难例负面（先扬后抑、委婉抱怨、反讽、无明显关键词，20 条）----
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "The art style looks great at first glance, unfortunately the story falls apart halfway and side quests feel empty.", "negative"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "I really wanted to love this sequel, yet the constant stuttering made it impossible to enjoy.", "negative"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "It looks sleek on the desk, if only the face buttons registered presses consistently.", "negative"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "Worked great for the first weekend, then the battery refused to hold more than an hour of charge.", "negative"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "Nice color and packaging, shame the sound feels muffled like listening through a tin can.", "negative"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "Great if you enjoy squeezing your skull in a vise after twenty minutes of gaming.", "negative"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "Wait for a deep sale. At seventy dollars there is barely six hours of actual content here.", "negative"),
    ("VG004", "Video Games", "NovaPlay", "Games|Action",
     "Promised an open world full of choices, delivered a linear hallway simulator instead.", "negative"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Beautiful keycaps, sadly the firmware freezes whenever I wake my laptop from sleep.", "negative"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "Feels okay for casual typing, but missed inputs during fast combos make me regret buying it.", "negative"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "Compact size is nice, though the viewing angles are washed out and shoulder buttons feel mushy.", "negative"),
    ("VG006", "Video Games", "RetroBox", "Consoles|Handheld",
     "Would have been a nice gift if the seller had shipped the right color instead of an opened return unit.", "negative"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "Graphics look shiny in screenshots, yet players still teleport through defenders during online play.", "negative"),
    ("VG007", "Video Games", "ApexSoft", "Games|Sports",
     "Nothing says next-gen like paying full price for a roster update with slower menus.", "negative"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "Love the shape, hate that the coating started peeling off after just three weeks.", "negative"),
    ("VG008", "Video Games", "GlidePro", "Accessories|Mice",
     "Expected an upgrade over my old office mouse, somehow tracking feels less stable than a ten-dollar one.", "negative"),
    ("VG001", "Video Games", "PixelForge", "Games|RPG",
     "前两小时体验很惊艳，可惜中后期素材复用严重，任务枯燥得让人提不起兴趣继续玩。", "negative"),
    ("VG002", "Video Games", "HyperGear", "Accessories|Controllers",
     "外观确实好看，只是肩键回弹发软，玩格斗游戏经常漏键，不太推荐。", "negative"),
    ("VG003", "Video Games", "SoundWave", "Accessories|Headsets",
     "佩戴挺舒服的，就是底噪电流声一直去不掉，开语音队友总说听不清。", "negative"),
    ("VG005", "Video Games", "KeyCraft", "Accessories|Keyboards",
     "颜值很高，但如果每天都要重新拔插接收器才能连上电脑，那还是算了吧。", "negative"),
)


def get_builtin_eval_rows() -> list[dict[str, Any]]:
    """返回内置 80 条开发评测样本（每次返回新副本，保证不污染全局常量）。"""
    return [
        {
            "parent_asin": asin,
            "main_category": cat,
            "store": store,
            "categories": cats,
            "review_text": text,
            "sentiment": label,
        }
        for asin, cat, store, cats, text, label in _RAW_SAMPLES
    ]
