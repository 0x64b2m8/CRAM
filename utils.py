import logging
import os
import sys
import re
from datetime import datetime
from colorama import init, Fore, Style

# 初始化 colorama，autoreset=True 表示每次打印后自动重置颜色
init(autoreset=True)


class Logger:
    def __init__(self, experiment_name="experiment"):
        # 1. 创建 logs 文件夹
        if not os.path.exists("logs"):
            os.makedirs("logs")

        # 2. 生成带时间戳的文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.log_filename = f"logs/{experiment_name}_{timestamp}.log"
        self.file_logging_enabled = os.environ.get("CRAM_FILE_LOGGING_ENABLED", "1") != "0"
        self.console_logging_enabled = os.environ.get("CRAM_CONSOLE_LOGGING_ENABLED", "1") != "0"

        # 3. 配置 File Logger (纯文本，无颜色)
        # 使用独立的 logger 名称，不干扰 root logger
        self.file_logger = logging.getLogger(f"{experiment_name}_file")
        self.file_logger.setLevel(logging.INFO)
        self.file_logger.propagate = False

        if self.file_logging_enabled and not self.file_logger.handlers:
            file_handler = logging.FileHandler(self.log_filename, encoding='utf-8')
            file_formatter = logging.Formatter('%(asctime)s - %(message)s')
            file_handler.setFormatter(file_formatter)
            self.file_logger.addHandler(file_handler)

        if self.console_logging_enabled:
            if self.file_logging_enabled:
                print(f"{Style.BRIGHT}{Fore.CYAN}✅ Log file created at: {self.log_filename}{Style.RESET_ALL}")
            else:
                print(f"{Style.BRIGHT}{Fore.CYAN}✅ File logging disabled for this run{Style.RESET_ALL}")

    def _strip_ansi(self, text):
        """去除 ANSI 颜色代码，用于写入文件"""
        ansi_escape = re.compile(r'\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])')
        return ansi_escape.sub('', text)

    def info(self, message, color=None, bold=False):
        """
        核心打印函数
        :param message: 内容
        :param color: colorama.Fore 颜色 (如 Fore.GREEN)
        :param bold: 是否加粗 (True/False)
        """
        # 1. 构造控制台输出样式 (带颜色，无时间戳)
        style_prefix = ""
        if bold:
            style_prefix += Style.BRIGHT
        if color:
            style_prefix += color

        console_msg = f"{style_prefix}{message}{Style.RESET_ALL}"

        # 2. 打印到控制台
        if self.console_logging_enabled:
            print(console_msg)

        # 3. 写入文件 (去除颜色代码，带时间戳由 logging 自动处理)
        if self.file_logging_enabled:
            clean_msg = self._strip_ansi(message)
            self.file_logger.info(clean_msg)

    def section(self, title):
        """打印大标题"""
        border = "=" * 60
        msg = f"\n{border}\n{title}\n{border}"
        self.info(msg, color=Fore.CYAN, bold=True)

    def sub_section(self, title):
        """打印小节标题"""
        msg = f"\n>>> {title}"
        self.info(msg, color=Fore.YELLOW, bold=True)

    def trade(self, action, price, wealth, ret):
        """专门用于打印交易动作"""
        if action == "BUY":
            color = Fore.GREEN
        elif action == "SELL":
            color = Fore.RED
        else:
            color = Fore.WHITE

        msg = f"[ACTION] {action:<4} @ {price:.2f} | Wealth: ${wealth:,.2f} ({ret:+.2f}%)"
        self.info(msg, color=color, bold=True)

        # test for git
