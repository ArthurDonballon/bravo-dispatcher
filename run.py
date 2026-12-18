"""Обучить модель и собрать автономную страницу диспетчера."""
import argparse
import demo
import metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('day', nargs='?', default='2025-11-17', help='Дата в формате ГГГГ-ММ-ДД')
    args = parser.parse_args()
    metrics.run(metrics.ROOT / 'data')
    demo.build(args.day)
