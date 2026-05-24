import time
import sys
import random
from colorama import Fore, Style, init

# 初始化 colorama
init(autoreset=True)


class SystemVisualizer:
    def __init__(self):
        # 严肃风控系统，打字速度稍微稳重一点
        self.typing_speed = 0.00
        self.line_delay = 0.0

    def _render_banner_line(self, text, color=Fore.CYAN):
        """逐行渲染 Banner，带打字机效果"""
        sys.stdout.write(color)
        for char in text:
            sys.stdout.write(char)
            sys.stdout.flush()
            time.sleep(self.typing_speed + random.uniform(0, 0.002))
        print(Style.RESET_ALL)
        time.sleep(self.line_delay)

    def _banner_cram(self):
        # CRAM 专属 ASCII Art
        banner_art = r"""
           ______  ____    ___      __  ___
          / ____/ / __ \  /   |    /  |/  /
         / /     / /_/ / / /| |   / /|_/ / 
        / /___  / _, _/ / ___ |  / /  / /  
        \____/ /_/ |_| /_/  |_| /_/  /_/   

        Multi-Agent Deliberation for Fair Credit Assessment
        """

        lines = banner_art.strip("\n").split('\n')
        print("\n")
        for line in lines:
            self._render_banner_line(line, color=Fore.BLUE)  # 改用深蓝色，更符合传统金融稳重的调性
        print("\n")

    def boot_sequence(self):
        """启动序列"""
        self._banner_cram()


if __name__ == "__main__":
    viz = SystemVisualizer()
    viz.boot_sequence()