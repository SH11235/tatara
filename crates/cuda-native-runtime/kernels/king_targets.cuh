#pragma once
#include <stdlib.h>

namespace king_targets {
// HalfKA_hm-merged の盤上駒は歩から龍まで自他交互、最後が両玉共通の面。
__host__ __device__ inline bool attacks(const int* board, int from, int to) {
    int kind = board[from] / 2;
    int x = to / 9 - from / 9, y = to % 9 - from % 9;
    int a = abs(x), b = abs(y);
    if (a == 0 && b == 0) return false;
    switch (kind) {
    case 0: return x == 0 && y == 1;
    case 1: if (x != 0 || y <= 0) return false; break;
    case 2: return a == 1 && y == 2;
    case 3: return a <= 1 && (y == 1 || (y == -1 && a == 1));
    case 4: return a <= 1 && b <= 1 && (y != -1 || x == 0);
    case 6: if (a + b == 1) return true; [[fallthrough]];
    case 5: if (a != b) return false; break;
    case 8: if (a == 1 && b == 1) return true; [[fallthrough]];
    case 7: if (x && y) return false; break;
    default: return a <= 1 && b <= 1;
    }
    int step = ((x > 0) - (x < 0)) * 9 + (y > 0) - (y < 0);
    for (int s = from + step; s != to; s += step)
        if (board[s] >= 0) return false;
    return true;
}

__host__ __device__ inline bool compute(const int* rows, int count, float* target) {
    int board[81], enemy[40], n = 0, king = -1, points = 0;
    for (int& p : board) p = -1;
    for (int i = 0; i < count; ++i) {
        if (unsigned(rows[i]) >= 45 * 1629) continue;
        king = rows[i] / 1629;
        int p = rows[i] % 1629;
        if (p < 90) {
            if ((p >= 1 && p < 20) || (p >= 39 && p < 79 && (p - 39) % 10 < 5)) ++points;
            if ((p >= 79 && p < 82) || (p >= 85 && p < 88)) points += 5;
            continue;
        }
        int sq = (p - 90) % 81, plane = (p - 90) / 81;
        board[sq] = plane;
        if (plane % 2 || (plane == 18 && sq != king)) {
            if (n == 40) return false;
            enemy[n++] = sq;
        } else if (plane != 18 && sq % 9 < 3) points += plane >= 10 ? 5 : 1;
    }
    if (king < 0 || board[king] != 18) return false;
    // 玉をどかしてから射線を調べ、玉の移動で開く利きも数える。
    board[king] = -1;
    int danger = 0, exits = 0;
    for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) {
        if ((!dx && !dy) || unsigned(king / 9 + dx) >= 9 || unsigned(king % 9 + dy) >= 9) continue;
        int to = king + dx * 9 + dy;
        bool hit = false;
        for (int j = 0; j < n && !hit; ++j) hit = attacks(board, enemy[j], to);
        danger += hit;
        exits += !hit && (board[to] < 0 || board[to] % 2 == 1);
    }
    target[0] = danger / 8.0F;
    target[1] = exits / 8.0F;
    target[2] = points / 54.0F;
    return true;
}
}
