import heapq
import sys


def solve():
    input = sys.stdin.buffer.readline
    n, m = map(int, input().split())

    graph = [[] for _ in range(n + 1)]
    indegree = [0] * (n + 1)

    for _ in range(m):
        start, finish = map(int, input().split())
        graph[start].append(finish)
        indegree[finish] += 1

    # Здесь начинается алгоритм Кана: сначала берём вершины без входящих рёбер.
    available = []
    for vertex in range(1, n + 1):
        if indegree[vertex] == 0:
            available.append(vertex)

    heapq.heapify(available)
    answer = []

    while available:
        # Из всех доступных берём операцию с меньшим номером.
        vertex = heapq.heappop(available)
        answer.append(vertex)

        for neighbor in graph[vertex]:
            indegree[neighbor] -= 1

            # Все зависимости выполнены — операцию тоже можно брать.
            if indegree[neighbor] == 0:
                heapq.heappush(available, neighbor)

    # Если кто-то остался, значит внутри графа есть цикл.
    if len(answer) != n:
        print("IMPOSSIBLE")
    else:
        print(*answer)


if __name__ == "__main__":
    solve()
