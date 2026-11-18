"""Reuse the native curve publisher with explicit width labels."""
from reproduction.textzoom.visual_neck import swan
swan.LABELS = {'Neck128-plain': '128通道等参数卷积Neck', 'Neck128-safm': '128通道SAFM Neck'}

if __name__ == '__main__':
    swan.main()
