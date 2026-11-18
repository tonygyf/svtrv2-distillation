"""Reuse native SwanLab curves in the existing project."""
from reproduction.textzoom.visual_neck import swan
swan.LABELS = {'NeckWidth-safm': 'SAFM64保留高度池化'}

if __name__ == '__main__':
    swan.main()
