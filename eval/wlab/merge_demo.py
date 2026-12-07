# -*- coding: utf-8 -*-
"""merge_demo.py —— "多窗合并（窗组）"对比渲染。

用途：验证"把相邻窗格合并成一樘窗/一组幕墙"的观感，并出一段对比视频。
按你的操作台习惯，建议把开关绑在 **M**（Merge）；V 在 demo_click 里已用作"窗户提示框"，
如果你想统一语义也可以改用 V，但 M 语义更直白、且和现有 WASD/RF/QE/I/U/T/G/L 都不冲突。

合并规则（可调）
    两个框能合：水平间隙 ≤ gap×两框中较小宽  且  竖直间隙 ≤ gap×两框中较小高
                且 合并后面积 ≤ max_grow × 成员平均面积  且 成员数 ≤ max_members
用法
    venv_yolo\\Scripts\\python.exe eval\\wlab\\track_video.py ...（原脚本已加 --merge）
"""
# 说明：实际合并逻辑在 track_video.py 内（--merge/--merge-gap/--merge-max-members），
# 这里保留一个说明文件，避免误以为有第二个实现。
print("请用 track_video.py --merge 生成合并版视频")
