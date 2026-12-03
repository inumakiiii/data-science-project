'''
Created on 2026年8月26日

@author: 30825
'''
from tkinter import simpledialog, Tk

root = Tk()
root.withdraw()

name = simpledialog.askstring("输入", "请输入你的名字：")
print(f"你好，{name}！欢迎！")