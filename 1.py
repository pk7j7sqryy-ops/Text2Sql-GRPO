"""
@Author:sunqiyu
@Time:2026/12/2
@Desc:这个是文档注释，代码说明------
"""
class Box:
    def __init__(self):
        self.val = 0

def modify_box(b):
    # 只是修改对象内部属性，没有 return
    b.val = 999

obj = Box()
modify_box(obj)
print(obj.val)  # 输出 999 ✅ 生效了
