// ============================================================================
// Xiangqi AI Engine (C++20) — v30 / v31 Champion Architecture
// Supports: UCCI / UCI protocol, Lazy SMP multi-threading, 64-bit Zobrist,
//           9-bit/10-bit Rotated Bitboards, 2-way Cache-Aligned TT,
//           Gravity + 1-ply Continuation History, Correction History,
//           Exact Mate Solver, and Built-in Balanced Arena Harness.
//
// Compile (Linux/macOS):
//   g++ -O3 -std=c++20 -march=native -flto -pthread xiangqi_ai.cpp -o xiangqi_ai
// Compile (Windows MinGW):
//   g++ -O3 -std=c++20 -march=native -pthread xiangqi_ai.cpp -o xiangqi_ai.exe
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <fstream>
#include <unordered_set>
#include <string>
#include <thread>
#include <random>
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#include <vector>

namespace xiangqi {

constexpr int R_KING = 1, R_ADV = 2, R_ELE = 3, R_HORSE = 4, R_ROOK = 5, R_CANNON = 6, R_PAWN = 7;
constexpr int MATE_SCORE = 29000;
constexpr int INF_SCORE  = 32000;
constexpr int MAX_PLY    = 64;
constexpr int MOVE_STRIDE = 128;
constexpr int MAX_HIST   = 16384;

constexpr int MG_VAL[8]   = {0, 10000, 200, 210, 415, 965, 490, 100};
constexpr int EG_VAL[8]   = {0, 10000, 210, 190, 470, 990, 430, 175};
constexpr int BASE_VAL[8] = {0, 10000, 200, 200, 420, 950, 460, 110};
constexpr int PHASE_VAL[8]= {0, 0, 0, 0, 2, 4, 2, 0};
constexpr int ATK_SCALE[7]= {0, 0, 18, 48, 95, 150, 210};
constexpr int HORSE_LEG_BONUS[5] = {-46, -24, 0, 10, 18};

constexpr int PST_RAW[8][90] = {
  {0},
  // R_KING
  {
    0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,1,4,1,0,0,0, 0,0,0,4,8,4,0,0,0, 0,0,0,8,15,8,0,0,0
  },
  // R_ADV
  {
    0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,16,0,16,0,0,0, 0,0,0,0,24,0,0,0,0, 0,0,0,18,0,18,0,0,0
  },
  // R_ELE
  {
    0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0,
    0,0,12,0,0,0,12,0,0, 0,0,0,0,0,0,0,0,0, 8,0,0,0,24,0,0,0,8, 0,0,0,0,0,0,0,0,0, 0,0,16,0,0,0,16,0,0
  },
  // R_HORSE
  {
    4,8,16,12,6,12,16,8,4, 6,14,26,38,24,38,26,14,6, 12,24,38,48,42,48,38,24,12,
    10,22,30,38,36,38,30,22,10, 8,18,26,30,30,30,26,18,8, 6,12,22,24,24,24,22,12,6,
    4,10,16,18,18,18,16,10,4, 2,8,16,12,14,12,16,8,2, 0,4,8,8,4,8,8,4,0, -6,0,4,4,-4,4,4,0,-6
  },
  // R_ROOK
  {
    18,22,24,30,32,30,24,22,18, 22,28,30,38,42,38,30,28,22, 16,24,26,30,30,30,26,24,16,
    14,22,22,26,26,26,22,22,14, 12,20,20,24,24,24,20,20,12, 10,18,18,22,22,22,18,18,10,
    8,14,14,18,18,18,14,14,8, 6,12,12,16,16,16,12,12,6, 4,12,10,14,12,14,10,12,4, -4,8,6,14,8,14,6,8,-4
  },
  // R_CANNON
  {
    8,10,10,14,18,14,10,10,8, 6,8,8,12,16,12,8,8,6, 8,10,12,18,24,18,12,10,8,
    6,8,10,12,22,12,10,8,6, 4,6,8,12,20,12,8,6,4, 2,4,6,10,18,10,6,4,2,
    2,4,4,8,16,8,4,4,2, 4,6,8,10,30,10,8,6,4, 2,4,6,8,12,8,6,4,2, 0,2,4,6,8,6,4,2,0
  },
  // R_PAWN
  {
    2,4,6,10,12,10,6,4,2, 22,32,42,58,66,58,42,32,22, 18,28,38,52,58,52,38,28,18,
    12,22,30,38,44,38,30,22,12, 8,14,20,26,32,26,20,14,8, 0,0,6,0,10,0,6,0,0,
    0,0,2,0,6,0,2,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0
  }
};

constexpr int EG_PAWN_RAW[90] = {
  4,8,12,18,20,18,12,8,4, 34,48,64,86,96,86,64,48,34, 28,42,56,74,82,74,56,42,28,
  18,30,42,54,60,54,42,30,18, 12,18,26,34,40,34,26,18,12, 0,0,4,0,8,0,4,0,0,
  0,0,2,0,6,0,2,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0, 0,0,0,0,0,0,0,0,0
};

// Global precomputed tables
struct Tables {
  int16_t BASE_VAL_OFF[15]{};
  int8_t  PHASE_OFF[15]{};
  int16_t PIECE_OFF_90[15]{};
  int16_t MG_PSQT[15 * 90]{};
  int16_t EG_PSQT[15 * 90]{};

  uint8_t SQ_ROW[90]{};
  uint8_t SQ_COL[90]{};

  int8_t COL_UP1[10 * 1024]{};
  int8_t COL_UP2[10 * 1024]{};
  int8_t COL_DN1[10 * 1024]{};
  int8_t COL_DN2[10 * 1024]{};
  int8_t ROW_L1[9 * 512]{};
  int8_t ROW_L2[9 * 512]{};
  int8_t ROW_R1[9 * 512]{};
  int8_t ROW_R2[9 * 512]{};

  uint64_t Z_PIECE[15 * 90]{};
  uint64_t Z_SIDE = 0;

  int8_t LMR_TABLE[32 * 64]{};

  // Precomputed horse moves & legs
  static constexpr int H_DR[8]  = {-2, -2, -1, -1, 1, 1, 2, 2};
  static constexpr int H_DC[8]  = {-1,  1, -2,  2,-2, 2,-1, 1};
  static constexpr int H_LR[8]  = {-1, -1,  0,  0, 0, 0, 1, 1};
  static constexpr int H_LC[8]  = { 0,  0, -1,  1,-1, 1, 0, 0};

  // Precomputed per-square move tables for non-sliding pieces
  uint8_t H_CNT[90]{};
  uint8_t H_TO[90][8]{};
  uint8_t H_LEG[90][8]{};

  // Reverse horse attacker tables (attacking square sq from src with leg)
  uint8_t H_ATT_CNT[90]{};
  uint8_t H_ATT_FROM[90][8]{};
  uint8_t H_ATT_LEG[90][8]{};

  uint8_t K_CNT[90]{};
  uint8_t K_TO[90][4]{};

  uint8_t A_CNT[90]{};
  uint8_t A_TO[90][4]{};

  uint8_t E_CNT[90]{};
  uint8_t E_TO[90][4]{};
  uint8_t E_EYE[90][4]{};

  Tables() {
    for (int p = -7; p <= 7; p++) {
      int a = p < 0 ? -p : p;
      BASE_VAL_OFF[p + 7] = static_cast<int16_t>(BASE_VAL[a]);
      PHASE_OFF[p + 7] = static_cast<int8_t>(PHASE_VAL[a]);
      PIECE_OFF_90[p + 7] = static_cast<int16_t>((p + 7) * 90);
    }

    for (int t = 1; t <= 7; t++) {
      for (int r = 0; r < 10; r++) {
        for (int c = 0; c < 9; c++) {
          int sq = r * 9 + c, msq = (9 - r) * 9 + c;
          int rMg = MG_VAL[t] + PST_RAW[t][sq];
          int rEg = EG_VAL[t] + (t == R_PAWN ? EG_PAWN_RAW[sq] : PST_RAW[t][sq]);
          if (t == R_ROOK) {
            if (c == 3 || c == 5) { rMg += 16; rEg += 10; }
            if (r <= 2) { rMg += 18; rEg += 10; }
            if (r == 1) { rMg += 6; rEg += 6; }
            if (r == 3) { rMg += 8; rEg += 6; }
            if (r == 5) { rMg += 6; }
            if (r == 9 && (c == 0 || c == 8)) rMg -= 10;
          } else if (t == R_HORSE) {
            if (r == 9) { rMg -= 16; rEg -= 10; }
            else if (r == 8) { rMg -= 6; }
            if (r == 2 && (c == 2 || c == 6)) { rMg += 14; rEg += 8; }
            if (r == 2 && (c == 3 || c == 5)) { rMg += 12; rEg += 8; }
            if (r == 4 && c >= 2 && c <= 6) { rMg += 6; }
          } else if (t == R_CANNON) {
            if (c == 4 && (r == 2 || r == 3 || r == 7)) { rMg += 12; rEg += 4; }
            if (r == 0 && c >= 3 && c <= 5) { rMg += 10; rEg += 4; }
            if (r == 9 && (c == 0 || c == 8)) { rMg -= 12; rEg -= 6; }
            if (r == 8 && (c == 1 || c == 7)) { rMg -= 6; }
          } else if (t == R_PAWN) {
            if (r <= 2 && c >= 3 && c <= 5) { rMg += 12; rEg += 18; }
            else if (r <= 3 && c >= 2 && c <= 6) { rMg += 6; rEg += 10; }
            if (r <= 4 && (c == 0 || c == 8)) { rMg -= 6; rEg -= 10; }
          }
          MG_PSQT[(t + 7) * 90 + sq]   = static_cast<int16_t>(rMg);
          EG_PSQT[(t + 7) * 90 + sq]   = static_cast<int16_t>(rEg);
          MG_PSQT[(-t + 7) * 90 + msq] = static_cast<int16_t>(-rMg);
          EG_PSQT[(-t + 7) * 90 + msq] = static_cast<int16_t>(-rEg);
        }
      }
    }

    for (int sq = 0; sq < 90; sq++) {
      SQ_ROW[sq] = static_cast<uint8_t>(sq / 9);
      SQ_COL[sq] = static_cast<uint8_t>(sq % 9);
    }

    for (int r = 0; r < 10; r++) {
      int base = r << 10;
      for (int mask = 0; mask < 1024; mask++) {
        int8_t u1 = -1, u2 = -1;
        for (int rr = r - 1; rr >= 0; rr--) {
          if ((mask >> rr) & 1) { if (u1 == -1) u1 = rr; else { u2 = rr; break; } }
        }
        COL_UP1[base + mask] = u1; COL_UP2[base + mask] = u2;
        int8_t d1 = -1, d2 = -1;
        for (int rr = r + 1; rr < 10; rr++) {
          if ((mask >> rr) & 1) { if (d1 == -1) d1 = rr; else { d2 = rr; break; } }
        }
        COL_DN1[base + mask] = d1; COL_DN2[base + mask] = d2;
      }
    }
    for (int c = 0; c < 9; c++) {
      int base = c << 9;
      for (int mask = 0; mask < 512; mask++) {
        int8_t l1 = -1, l2 = -1;
        for (int cc = c - 1; cc >= 0; cc--) {
          if ((mask >> cc) & 1) { if (l1 == -1) l1 = cc; else { l2 = cc; break; } }
        }
        ROW_L1[base + mask] = l1; ROW_L2[base + mask] = l2;
        int8_t r1 = -1, r2 = -1;
        for (int cc = c + 1; cc < 9; cc++) {
          if ((mask >> cc) & 1) { if (r1 == -1) r1 = cc; else { r2 = cc; break; } }
        }
        ROW_R1[base + mask] = r1; ROW_R2[base + mask] = r2;
      }
    }

    // SplitMix64 Zobrist keys
    uint64_t seed = 0x9e3779b97f4a7c15ULL;
    auto next64 = [&]() -> uint64_t {
      uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
      return z ^ (z >> 31);
    };
    for (int i = 0; i < 15 * 90; i++) Z_PIECE[i] = next64();
    Z_SIDE = next64();

    for (int d = 1; d < 32; d++) {
      for (int m = 1; m < 64; m++) {
        LMR_TABLE[d * 64 + m] = static_cast<int8_t>(std::max(0, static_cast<int>(std::floor(0.75 + std::log(d) * std::log(m) / 2.00))));
      }
    }

    // Precompute Horse, King, Advisor, Elephant tables
    constexpr int K_DR[4] = {-1, 1, 0, 0}, K_DC[4] = {0, 0, -1, 1};
    constexpr int A_DR[4] = {-1, -1, 1, 1}, A_DC[4] = {-1, 1, -1, 1};
    constexpr int E_DR[4] = {-2, -2, 2, 2}, E_DC[4] = {-2, 2, -2, 2};
    constexpr int E_ER[4] = {-1, -1, 1, 1}, E_EC[4] = {-1, 1, -1, 1};

    for (int sq = 0; sq < 90; sq++) {
      int r = sq / 9, c = sq % 9;
      // Horse outgoing
      for (int k = 0; k < 8; k++) {
        int nr = r + H_DR[k], nc = c + H_DC[k];
        if (nr >= 0 && nr < 10 && nc >= 0 && nc < 9) {
          int lr = r + H_LR[k], lc = c + H_LC[k];
          H_TO[sq][H_CNT[sq]]  = static_cast<uint8_t>(nr * 9 + nc);
          H_LEG[sq][H_CNT[sq]] = static_cast<uint8_t>(lr * 9 + lc);
          H_CNT[sq]++;
          // Reverse attacker onto nr*9+nc from sq via leg lr*9+lc
          int dst = nr * 9 + nc;
          H_ATT_FROM[dst][H_ATT_CNT[dst]] = static_cast<uint8_t>(sq);
          H_ATT_LEG[dst][H_ATT_CNT[dst]]  = static_cast<uint8_t>(lr * 9 + lc);
          H_ATT_CNT[dst]++;
        }
      }
      // King (both palaces)
      if ((r <= 2 || r >= 7) && c >= 3 && c <= 5) {
        int rMin = (r <= 2) ? 0 : 7, rMax = (r <= 2) ? 2 : 9;
        for (int k = 0; k < 4; k++) {
          int nr = r + K_DR[k], nc = c + K_DC[k];
          if (nr >= rMin && nr <= rMax && nc >= 3 && nc <= 5) {
            K_TO[sq][K_CNT[sq]++] = static_cast<uint8_t>(nr * 9 + nc);
          }
        }
        // Advisor
        for (int k = 0; k < 4; k++) {
          int nr = r + A_DR[k], nc = c + A_DC[k];
          if (nr >= rMin && nr <= rMax && nc >= 3 && nc <= 5) {
            A_TO[sq][A_CNT[sq]++] = static_cast<uint8_t>(nr * 9 + nc);
          }
        }
      }
      // Elephant (cannot cross river)
      int erMin = (r <= 4) ? 0 : 5, erMax = (r <= 4) ? 4 : 9;
      for (int k = 0; k < 4; k++) {
        int nr = r + E_DR[k], nc = c + E_DC[k];
        if (nr >= erMin && nr <= erMax && nc >= 0 && nc < 9) {
          E_TO[sq][E_CNT[sq]]  = static_cast<uint8_t>(nr * 9 + nc);
          E_EYE[sq][E_CNT[sq]] = static_cast<uint8_t>((r + E_ER[k]) * 9 + (c + E_EC[k]));
          E_CNT[sq]++;
        }
      }
    }
  }
};

const Tables T;

// ============================================================================
// Transposition Table (1-way for v30 parity, 2-way cache-aligned for v31)
// ============================================================================
struct TTEntry {
  uint64_t key;
  int16_t  score;
  uint16_t move;
  uint8_t  depth;
  uint8_t  flag; // 0=empty, 1=exact, 2=lower, 3=upper
  uint8_t  age;
  uint8_t  pad;
};
static_assert(sizeof(TTEntry) == 16, "TTEntry must be 16 bytes");

struct TranspositionTable {
  std::vector<TTEntry> table;
  size_t mask = 0;
  bool twoWay = true;

  explicit TranspositionTable(size_t mb = 64, bool two_way = true) { resize(mb, two_way); }

  void resize(size_t mb, bool two_way) {
    twoWay = two_way;
    size_t bytes = std::max<size_t>(1, mb) * 1024ULL * 1024ULL;
    size_t entries = 1;
    while ((entries << 1) * sizeof(TTEntry) <= bytes) entries <<= 1;
    table.assign(entries, TTEntry{0, 0, 0, 0, 0, 0, 0});
    mask = twoWay ? ((entries >> 1) - 1) : (entries - 1);
  }

  void clear() {
    std::memset(table.data(), 0, table.size() * sizeof(TTEntry));
  }

  inline bool probe(uint64_t key, TTEntry& out) const {
    if (twoWay) {
      size_t idx = (key & mask) << 1;
      const TTEntry& e0 = table[idx];
      if (e0.flag && e0.key == key) { out = e0; return true; }
      const TTEntry& e1 = table[idx + 1];
      if (e1.flag && e1.key == key) { out = e1; return true; }
      return false;
    } else {
      const TTEntry& e = table[key & mask];
      if (e.flag && e.key == key) { out = e; return true; }
      return false;
    }
  }

  inline void store(uint64_t key, int score, uint16_t move, int depth, uint8_t flag, uint8_t age) {
    if (twoWay) {
      size_t idx = (key & mask) << 1;
      TTEntry& e0 = table[idx];
      TTEntry& e1 = table[idx + 1];
      if (e0.key == key) {
        if (move || !e0.move) e0.move = move;
        if (flag == 1 || depth >= e0.depth - 1 || e0.age != age) {
          e0.score = static_cast<int16_t>(score);
          e0.depth = static_cast<uint8_t>(depth);
          e0.flag  = flag;
          e0.age   = age;
        }
        return;
      }
      if (e1.key == key) {
        if (move || !e1.move) e1.move = move;
        if (flag == 1 || depth >= e1.depth - 1 || e1.age != age) {
          e1.score = static_cast<int16_t>(score);
          e1.depth = static_cast<uint8_t>(depth);
          e1.flag  = flag;
          e1.age   = age;
        }
        return;
      }
      // Pick replacement slot: empty, stale age, or shallower depth
      TTEntry* victim = &e0;
      if (e0.flag != 0) {
        if (e1.flag == 0) victim = &e1;
        else {
          int s0 = (e0.age == age ? 256 : 0) + e0.depth;
          int s1 = (e1.age == age ? 256 : 0) + e1.depth;
          if (s1 < s0) victim = &e1;
        }
      }
      victim->key   = key;
      victim->score = static_cast<int16_t>(score);
      victim->move  = move;
      victim->depth = static_cast<uint8_t>(depth);
      victim->flag  = flag;
      victim->age   = age;
    } else {
      TTEntry& e = table[key & mask];
      if (e.flag == 0 || e.age != age || depth >= static_cast<int>(e.depth) - 1 || e.key == key) {
        e.key   = key;
        e.score = static_cast<int16_t>(score);
        e.move  = move ? move : (e.key == key ? e.move : 0);
        e.depth = static_cast<uint8_t>(depth);
        e.flag  = flag;
        e.age   = age;
      }
    }
  }
};

// ============================================================================
// ============================================================================
// HalfKP-9720 -> Hx2 -> B Output Buckets (SCReLU) Quantized NNUE (v35 AVX2)
// Supports both:
//   - "XQNNUE01" (v34 legacy): uint32 feat=9720 | uint32 hidden=256 (B=1)
//   - "XQNNUE02" (v35/v36):    uint32 feat=9720 | uint32 hidden<=512 | uint32 buckets<=8
//   - "XQNNUE03" (v37/v38):    uint32 feat=6480 | uint32 hidden<=512 | uint32 buckets<=8 (6-bucket Half-Board Mirror Fold)
//   - "XQNNUE04" (v39 HalfKAv2_hm): uint32 feat=7020 | uint32 hidden<=512 | uint32 buckets<=8 (6-bucket Fold + Enemy King plane 12)
//     int16 ft_weight[feat * H]       (scale QA=255)
//     int16 ft_bias[H]                (scale QA=255)
//     int16 out_weight[B * 2 * H]     (scale QB=64, per bucket: [0..H-1]=STM, [H..2H-1]=NSTM)
//     int32 out_bias[B]               (scale QA*QB)
// ============================================================================
constexpr int NNUE_K_PLANES      = 9;
constexpr int NNUE_K_PLANES_FOLD = 6;
constexpr int NNUE_P_PLANES      = 12; // 0..5 friendly A/E/N/R/C/P, 6..11 enemy A/E/N/R/C/P
constexpr int NNUE_P_PLANES_KA   = 13; // + plane 12 = enemy King (HalfKAv2_hm)
constexpr int NNUE_FEATS         = NNUE_K_PLANES * NNUE_P_PLANES * 90;         // 9720
constexpr int NNUE_FEATS_FOLD    = NNUE_K_PLANES_FOLD * NNUE_P_PLANES * 90;    // 6480
constexpr int NNUE_FEATS_KA_FOLD = NNUE_K_PLANES_FOLD * NNUE_P_PLANES_KA * 90; // 7020
constexpr int NNUE_MAX_H         = 1024; // v44: supports H=384, 512, 768, 1024
constexpr int NNUE_MAX_BUCKETS   = 8;
constexpr int NNUE_QA            = 255;
constexpr int NNUE_QB            = 64;
constexpr int NNUE_SCALE         = 400;

inline int nnueKingBucketInfo(int persp, int kSq, bool folded, bool& outMirror) {
  outMirror = false;
  if (kSq < 0 || kSq >= 90) return folded ? 3 : 4;
  int sq = (persp == 0) ? kSq : (89 - kSq);
  int r = sq / 9, c = sq % 9;
  int br = std::clamp(r - 7, 0, 2);
  int bc = std::clamp(c - 3, 0, 2);
  if (!folded) return br * 3 + bc;
  // Fold right palace file (bc==2) onto left palace file (bc==0) by mirroring board horizontally.
  if (bc == 2) {
    outMirror = true;
    bc = 0;
  }
  return br * 2 + bc; // 0..5
}

inline int nnueFeatureIdx(int persp, int kBucket, int sq, int piece, bool mirror = false, bool includeEnemyKing = false) {
  int absP = piece > 0 ? piece : -piece;
  if (absP < R_KING || absP > R_PAWN) return -1;
  bool friendly = (persp == 0) ? (piece > 0) : (piece < 0);
  int plane = -1;
  if (absP == R_KING) {
    if (!includeEnemyKing || friendly) return -1;
    plane = 12; // Enemy King plane in HalfKAv2_hm
  } else {
    plane = (friendly ? 0 : 6) + (absP - 2); // 0..11
  }
  int sqIdx = (persp == 0) ? sq : (89 - sq);
  if (mirror) {
    int r = sqIdx / 9, c = sqIdx % 9;
    sqIdx = r * 9 + (8 - c);
  }
  const int bucketStride = includeEnemyKing ? (NNUE_P_PLANES_KA * 90) : (NNUE_P_PLANES * 90);
  return kBucket * bucketStride + plane * 90 + sqIdx;
}

inline int nnueOutputBucket(int totalPieces, int numBuckets) {
  if (numBuckets <= 1) return 0;
  return std::clamp((totalPieces - 2) / 4, 0, numBuckets - 1);
}

struct NNUEWeights {
  int numFeats = NNUE_FEATS;
  int hidden = 256;
  int numBuckets = 1;
  bool folded = false;
  bool includeEnemyKing = false;
  bool hasPsqt = false;
  bool fastMaddSafe = false;
  std::vector<int16_t> ftWeight; // [numFeats * hidden]
  std::vector<int32_t> psqtWeight; // [numFeats * NNUE_MAX_BUCKETS], in 1/64 cp units (stride 8 for 1x AVX2 op)
  alignas(32) int16_t ftBias[NNUE_MAX_H]{};
  alignas(32) int16_t outWeight[NNUE_MAX_BUCKETS * NNUE_MAX_H * 2]{};
  int32_t outBias[NNUE_MAX_BUCKETS]{};
  bool loaded = false;

  bool load(const std::string& path) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin.is_open()) return false;
    char magic[8]{};
    uint32_t fSize = 0, hSize = 0, bSize = 1;
    fin.read(magic, 8);
    fin.read(reinterpret_cast<char*>(&fSize), 4);
    fin.read(reinterpret_cast<char*>(&hSize), 4);
    bool isV1 = (std::memcmp(magic, "XQNNUE01", 8) == 0);
    bool isV2 = (std::memcmp(magic, "XQNNUE02", 8) == 0);
    bool isV3 = (std::memcmp(magic, "XQNNUE03", 8) == 0);
    bool isV4 = (std::memcmp(magic, "XQNNUE04", 8) == 0);
    bool isV7 = (std::memcmp(magic, "XQNNUE07", 8) == 0);
    if (isV2 || isV3 || isV4 || isV7) {
      fin.read(reinterpret_cast<char*>(&bSize), 4);
    }
    uint32_t expectedFeats = (isV4 || isV7) ? NNUE_FEATS_KA_FOLD : (isV3 ? NNUE_FEATS_FOLD : NNUE_FEATS);
    if ((!isV1 && !isV2 && !isV3 && !isV4 && !isV7) || fSize != expectedFeats || hSize == 0 || hSize > NNUE_MAX_H || (hSize % 16) != 0 ||
        bSize == 0 || bSize > NNUE_MAX_BUCKETS) {
      std::cerr << "[NNUE] Invalid header in " << path << " (f=" << fSize << " h=" << hSize << " b=" << bSize << ")\n";
      return false;
    }
    numFeats = static_cast<int>(fSize);
    folded = (isV3 || isV4 || isV7);
    includeEnemyKing = (isV4 || isV7);
    hasPsqt = isV7;
    hidden = static_cast<int>(hSize);
    numBuckets = static_cast<int>(bSize);
    ftWeight.resize(static_cast<size_t>(numFeats) * hidden);
    fin.read(reinterpret_cast<char*>(ftWeight.data()), static_cast<std::streamsize>(ftWeight.size() * sizeof(int16_t)));
    fin.read(reinterpret_cast<char*>(ftBias), hidden * sizeof(int16_t));
    fin.read(reinterpret_cast<char*>(outWeight), static_cast<std::streamsize>(numBuckets * hidden * 2 * sizeof(int16_t)));
    fin.read(reinterpret_cast<char*>(outBias), static_cast<std::streamsize>(numBuckets * sizeof(int32_t)));
    psqtWeight.clear();
    if (hasPsqt) {
      psqtWeight.assign(static_cast<size_t>(numFeats) * NNUE_MAX_BUCKETS, 0);
      if (numBuckets == NNUE_MAX_BUCKETS) {
        fin.read(reinterpret_cast<char*>(psqtWeight.data()), static_cast<std::streamsize>(psqtWeight.size() * sizeof(int32_t)));
      } else {
        std::vector<int32_t> tmp(static_cast<size_t>(numFeats) * numBuckets);
        fin.read(reinterpret_cast<char*>(tmp.data()), static_cast<std::streamsize>(tmp.size() * sizeof(int32_t)));
        for (int f = 0; f < numFeats; f++) {
          for (int b = 0; b < numBuckets; b++) {
            psqtWeight[static_cast<size_t>(f) * NNUE_MAX_BUCKETS + b] = tmp[static_cast<size_t>(f) * numBuckets + b];
          }
        }
      }
    }
    loaded = fin.good();
    if (loaded) {
      int maxAbsW = 0;
      int totalOut = numBuckets * hidden * 2;
      for (int i = 0; i < totalOut; i++) {
        int a = outWeight[i] < 0 ? -static_cast<int>(outWeight[i]) : static_cast<int>(outWeight[i]);
        if (a > maxAbsW) maxAbsW = a;
      }
      // Per-perspective reduction into int64 guarantees zero int32 overflow up to H=1024!
      fastMaddSafe = (maxAbsW <= 127);
    }
    return loaded;
  }

  inline void psqtAddInPlace(int32_t* pAcc, int feat) const {
    const int32_t* w = psqtWeight.data() + static_cast<size_t>(feat) * NNUE_MAX_BUCKETS;
#if defined(__AVX2__)
    __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pAcc));
    __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pAcc), _mm256_add_epi32(a, b));
#else
    for (int i = 0; i < NNUE_MAX_BUCKETS; i++) pAcc[i] += w[i];
#endif
  }

  inline void psqtSubInPlace(int32_t* pAcc, int feat) const {
    const int32_t* w = psqtWeight.data() + static_cast<size_t>(feat) * NNUE_MAX_BUCKETS;
#if defined(__AVX2__)
    __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pAcc));
    __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(pAcc), _mm256_sub_epi32(a, b));
#else
    for (int i = 0; i < NNUE_MAX_BUCKETS; i++) pAcc[i] -= w[i];
#endif
  }

  inline void psqtSubAdd(int32_t* dst, const int32_t* src, int fSub, int fAdd) const {
    const int32_t* wSub = psqtWeight.data() + static_cast<size_t>(fSub) * NNUE_MAX_BUCKETS;
    const int32_t* wAdd = psqtWeight.data() + static_cast<size_t>(fAdd) * NNUE_MAX_BUCKETS;
#if defined(__AVX2__)
    __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSub));
    __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wAdd));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_add_epi32(_mm256_sub_epi32(a, s), p));
#else
    for (int i = 0; i < NNUE_MAX_BUCKETS; i++) dst[i] = src[i] - wSub[i] + wAdd[i];
#endif
  }

  inline void psqtSubAddSub(int32_t* dst, const int32_t* src, int fSub1, int fAdd, int fSub2) const {
    const int32_t* wSub1 = psqtWeight.data() + static_cast<size_t>(fSub1) * NNUE_MAX_BUCKETS;
    const int32_t* wAdd  = psqtWeight.data() + static_cast<size_t>(fAdd)  * NNUE_MAX_BUCKETS;
    const int32_t* wSub2 = psqtWeight.data() + static_cast<size_t>(fSub2) * NNUE_MAX_BUCKETS;
#if defined(__AVX2__)
    __m256i a  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSub1));
    __m256i p  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wAdd));
    __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSub2));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), _mm256_sub_epi32(_mm256_add_epi32(_mm256_sub_epi32(a, s1), p), s2));
#else
    for (int i = 0; i < NNUE_MAX_BUCKETS; i++) dst[i] = src[i] - wSub1[i] + wAdd[i] - wSub2[i];
#endif
  }

  inline void accAddInPlace(int16_t* acc, int feat) const {
    const int16_t* w = ftWeight.data() + static_cast<size_t>(feat) * hidden;
    const int H = hidden;
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 16) {
      __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(acc + i));
      __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(acc + i), _mm256_add_epi16(a, b));
    }
#else
    for (int i = 0; i < H; i++) acc[i] = static_cast<int16_t>(acc[i] + w[i]);
#endif
  }

  // Fused single-pass quiet-move accumulator update: dst = src - wSub + wAdd
  inline void accSubAdd(int16_t* dst, const int16_t* src, int fSub, int fAdd) const {
    const int H = hidden;
    const int16_t* wSub = ftWeight.data() + static_cast<size_t>(fSub) * H;
    const int16_t* wAdd = ftWeight.data() + static_cast<size_t>(fAdd) * H;
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 16) {
      __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      __m256i s = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSub + i));
      __m256i p = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wAdd + i));
      a = _mm256_add_epi16(_mm256_sub_epi16(a, s), p);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), a);
    }
#else
    for (int i = 0; i < H; i++) dst[i] = static_cast<int16_t>(src[i] - wSub[i] + wAdd[i]);
#endif
  }

  // Fused single-pass capture-move accumulator update: dst = src - wSub1 + wAdd - wSub2
  inline void accSubAddSub(int16_t* dst, const int16_t* src, int fSub1, int fAdd, int fSub2) const {
    const int H = hidden;
    const int16_t* wSub1 = ftWeight.data() + static_cast<size_t>(fSub1) * H;
    const int16_t* wAdd  = ftWeight.data() + static_cast<size_t>(fAdd)  * H;
    const int16_t* wSub2 = ftWeight.data() + static_cast<size_t>(fSub2) * H;
#if defined(__AVX2__)
    for (int i = 0; i < H; i += 16) {
      __m256i a  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
      __m256i s1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSub1 + i));
      __m256i p  = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wAdd + i));
      __m256i s2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wSub2 + i));
      a = _mm256_sub_epi16(_mm256_add_epi16(_mm256_sub_epi16(a, s1), p), s2);
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), a);
    }
#else
    for (int i = 0; i < H; i++) dst[i] = static_cast<int16_t>(src[i] - wSub1[i] + wAdd[i] - wSub2[i]);
#endif
  }

  inline int evaluateFromAccScalar(const int16_t* stmAcc, const int16_t* nstmAcc, int bucket,
                                   const int32_t* psqtStm = nullptr, const int32_t* psqtNstm = nullptr) const {
    const int H = hidden;
    const int16_t* wStm  = outWeight + static_cast<size_t>(bucket) * (H * 2);
    const int16_t* wNstm = wStm + H;
    int64_t sum = 0;
    for (int i = 0; i < H; i++) {
      int32_t a = std::clamp<int32_t>(stmAcc[i], 0, NNUE_QA);
      sum += static_cast<int64_t>(a * a) * wStm[i];
    }
    for (int i = 0; i < H; i++) {
      int32_t a = std::clamp<int32_t>(nstmAcc[i], 0, NNUE_QA);
      sum += static_cast<int64_t>(a * a) * wNstm[i];
    }
    int64_t scaled = ((sum / NNUE_QA) + static_cast<int64_t>(outBias[bucket])) * NNUE_SCALE;
    int sc = static_cast<int>(scaled / (NNUE_QA * NNUE_QB));
    if (hasPsqt && psqtStm && psqtNstm) {
      sc += static_cast<int>((static_cast<int64_t>(psqtStm[bucket]) - static_cast<int64_t>(psqtNstm[bucket])) / 128);
    }
    return sc;
  }

  inline int evaluateFromAcc(const int16_t* stmAcc, const int16_t* nstmAcc, int bucket = 0,
                             const int32_t* psqtStm = nullptr, const int32_t* psqtNstm = nullptr) const {
    const int H = hidden;
    const int16_t* wStm  = outWeight + static_cast<size_t>(bucket) * (H * 2);
    const int16_t* wNstm = wStm + H;
    int64_t sum = 0;
#if defined(__AVX2__)
    if (fastMaddSafe) {
      // Per-perspective int32 accumulation -> reduced to int64 (zero overflow up to H=1024, bit-exact!)
      const __m256i zero = _mm256_setzero_si256();
      const __m256i qa16 = _mm256_set1_epi16(NNUE_QA);
      auto hsum256_to_i64 = [](__m256i v) -> int64_t {
        __m128i lo = _mm256_castsi256_si128(v);
        __m128i hi = _mm256_extracti128_si256(v, 1);
        __m128i s4 = _mm_add_epi32(lo, hi);
        __m128i s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
        __m128i s1 = _mm_add_epi32(s2, _mm_srli_si128(s2, 4));
        return static_cast<int64_t>(_mm_cvtsi128_si32(s1));
      };
      if (H <= 512) {
        __m256i acc32 = _mm256_setzero_si256();
        for (int i = 0; i < H; i += 16) {
          __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(stmAcc + i));
          __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wStm + i));
          a = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa16);
          acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(a, w), a));
        }
        for (int i = 0; i < H; i += 16) {
          __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nstmAcc + i));
          __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wNstm + i));
          a = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa16);
          acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(a, w), a));
        }
        sum = hsum256_to_i64(acc32);
      } else {
        auto accumFastHalf = [&](const int16_t* aPtr, const int16_t* wPtr) -> int64_t {
          __m256i acc32 = _mm256_setzero_si256();
          for (int i = 0; i < H; i += 16) {
            __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(aPtr + i));
            __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wPtr + i));
            a = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa16);
            acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_mullo_epi16(a, w), a));
          }
          return hsum256_to_i64(acc32);
        };
        sum = accumFastHalf(stmAcc, wStm) + accumFastHalf(nstmAcc, wNstm);
      }
    } else {
      const __m256i zero = _mm256_setzero_si256();
      const __m256i qa32 = _mm256_set1_epi32(NNUE_QA);
      __m256i acc64_0 = _mm256_setzero_si256();
      __m256i acc64_1 = _mm256_setzero_si256();
      auto accumulateHalf = [&](const int16_t* aPtr, const int16_t* wPtr) {
        for (int i = 0; i < H; i += 8) {
          __m128i a16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(aPtr + i));
          __m128i w16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wPtr + i));
          __m256i a32 = _mm256_cvtepi16_epi32(a16);
          __m256i w32 = _mm256_cvtepi16_epi32(w16);
          a32 = _mm256_max_epi32(zero, _mm256_min_epi32(a32, qa32));
          __m256i sq = _mm256_mullo_epi32(a32, a32);
          __m256i prod = _mm256_mullo_epi32(sq, w32);
          acc64_0 = _mm256_add_epi64(acc64_0, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(prod)));
          acc64_1 = _mm256_add_epi64(acc64_1, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(prod, 1)));
        }
      };
      accumulateHalf(stmAcc, wStm);
      accumulateHalf(nstmAcc, wNstm);
      __m256i tot = _mm256_add_epi64(acc64_0, acc64_1);
      int64_t tmp[4];
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(tmp), tot);
      sum = tmp[0] + tmp[1] + tmp[2] + tmp[3];
    }
#else
    return evaluateFromAccScalar(stmAcc, nstmAcc, bucket, psqtStm, psqtNstm);
#endif
    int64_t scaled = ((sum / NNUE_QA) + static_cast<int64_t>(outBias[bucket])) * NNUE_SCALE;
    int sc = static_cast<int>(scaled / (NNUE_QA * NNUE_QB));
    if (hasPsqt && psqtStm && psqtNstm) {
      sc += static_cast<int>((static_cast<int64_t>(psqtStm[bucket]) - static_cast<int64_t>(psqtNstm[bucket])) / 128);
    }
    return sc;
  }
};

// Binary self-play training record (exact 96 bytes, little-endian)
#pragma pack(push, 1)
struct DataGenRecord {
  int8_t  board[90];
  int8_t  side;   // +1 Red, -1 Black
  int8_t  wdl;    // +1 Red win, 0 Draw, -1 Black win
  int16_t score;  // STM-perspective search score in centipawns
  int16_t ply;
};
#pragma pack(pop)
static_assert(sizeof(DataGenRecord) == 96, "DataGenRecord must be 96 bytes");

// Engine Variant Config (for clean C++ Arena A/B testing!)
// ============================================================================
struct EngineConfig {
  bool twoWayTT      = false;
  bool qSearchTT     = false;
  bool lmrImproving  = false;
  bool corrHist      = false;
  bool searchFix     = false;
  bool fastSEE       = false;
  bool v33Opt        = false; // TT-move early exit + zero-dup inCheck + TT staticEval refinement
  bool v34Search     = false; // Deeper RFP d<=6, stronger NMP, Razoring d<=2, HistPrune, 2-ply follHist, delta=25
  bool v34MultiCorr  = false; // Stockfish-17 style dual Pawn + Non-Pawn Correction History
  bool v35NnueSearch = false; // NNUE-calibrated RFP / Razoring / NMP margins
  size_t hashMB      = 32;
};

struct SearchResult {
  uint16_t bestMove = 0;
  int score = 0;
  int depth = 0;
  uint64_t nodes = 0;
  int timeMs = 1;
};

// ============================================================================
// Coordinate & FEN Utilities (UCI / UCCI format: a0-i9, row 0 = rank 9)
// ============================================================================
inline std::string moveToUci(uint16_t m) {
  if (!m) return "0000";
  int from = m >> 7, to = m & 0x7f;
  char s[5];
  s[0] = static_cast<char>('a' + (from % 9));
  s[1] = static_cast<char>('0' + (9 - from / 9));
  s[2] = static_cast<char>('a' + (to % 9));
  s[3] = static_cast<char>('0' + (9 - to / 9));
  s[4] = '\0';
  return std::string(s);
}

inline uint16_t uciToMove(const std::string& s) {
  if (s.size() < 4) return 0;
  int fc = s[0] - 'a', fr = 9 - (s[1] - '0');
  int tc = s[2] - 'a', tr = 9 - (s[3] - '0');
  if (fc < 0 || fc > 8 || fr < 0 || fr > 9 || tc < 0 || tc > 8 || tr < 0 || tr > 9) return 0;
  return static_cast<uint16_t>(((fr * 9 + fc) << 7) | (tr * 9 + tc));
}

inline std::array<int8_t, 90> parseFen(const std::string& fen, int& sideOut) {
  std::array<int8_t, 90> b{};
  int r = 0, c = 0;
  size_t i = 0;
  for (; i < fen.size() && fen[i] != ' '; i++) {
    char ch = fen[i];
    if (ch == '/') { r++; c = 0; }
    else if (ch >= '1' && ch <= '9') { c += ch - '0'; }
    else {
      int p = 0;
      switch (ch) {
        case 'K': p = R_KING; break;   case 'k': p = -R_KING; break;
        case 'A': p = R_ADV; break;    case 'a': p = -R_ADV; break;
        case 'B': case 'E': p = R_ELE; break;
        case 'b': case 'e': p = -R_ELE; break;
        case 'N': case 'H': p = R_HORSE; break;
        case 'n': case 'h': p = -R_HORSE; break;
        case 'R': p = R_ROOK; break;   case 'r': p = -R_ROOK; break;
        case 'C': p = R_CANNON; break; case 'c': p = -R_CANNON; break;
        case 'P': p = R_PAWN; break;   case 'p': p = -R_PAWN; break;
      }
      if (r < 10 && c < 9) b[r * 9 + c] = static_cast<int8_t>(p);
      c++;
    }
  }
  sideOut = 1;
  while (i < fen.size() && fen[i] == ' ') i++;
  if (i < fen.size() && (fen[i] == 'b' || fen[i] == 'B')) sideOut = -1;
  return b;
}

const std::string START_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w";

// ============================================================================
// Core Searcher Worker (Thread-local state, shared TT)
// ============================================================================
struct Worker {
  TranspositionTable* tt;
  EngineConfig cfg;
  const NNUEWeights* nnue = nullptr;
  struct AccDelta { int16_t from = 0, to = 0, piece = 0, cap = 0; };
  alignas(32) mutable int16_t accStack[MAX_PLY + 8][2][NNUE_MAX_H]{};
  alignas(32) mutable int32_t psqtStack[MAX_PLY + 8][2][NNUE_MAX_BUCKETS]{};
  mutable bool accComputed[MAX_PLY + 8][2]{};
  AccDelta accDelta[MAX_PLY + 8]{};
  int accPly = 0;

  int8_t   board[90]{};
  uint16_t rowMask[10]{};
  uint16_t colMask[9]{};
  int8_t   redList[16]{}, blkList[16]{};
  int      redCount = 0, blkCount = 0;
  int8_t   sqSlot[90]{};
  int      rKingSq = -1, bKingSq = -1;
  int      incMg = 0, incEg = 0, incPhase = 0;
  uint64_t pawnHash = 0;
  uint64_t nonPawnHash = 0;

  uint16_t moveStack[MAX_PLY * MOVE_STRIDE]{};
  int32_t  scoreStack[MAX_PLY * MOVE_STRIDE]{};
  int16_t  quietTried[MAX_PLY * MOVE_STRIDE]{};
  int16_t  evalStack[MAX_PLY]{};
  uint16_t killer1[MAX_PLY]{}, killer2[MAX_PLY]{};
  int32_t  historyTable[1350]{};
  std::unique_ptr<int16_t[]> contHist;
  std::unique_ptr<int16_t[]> follHist;
  uint16_t counterMoves[1350]{};
  int16_t  corrHist[2][16384]{};        // Pawn-structure staticEval correction history
  int16_t  nonPawnCorrHist[2][16384]{}; // Non-pawn material/structure staticEval correction history
  uint64_t pathHash[256]{};

  uint8_t  ttAge = 1;
  uint64_t nodes = 0;
  bool     aborted = false;
  bool     exactMateMode = false;
  std::atomic<bool>* stopFlag = nullptr;
  std::chrono::steady_clock::time_point deadline;

  Worker(TranspositionTable* sharedTT, EngineConfig c)
      : tt(sharedTT), cfg(c), contHist(std::make_unique<int16_t[]>(1350 * 1350)), follHist(std::make_unique<int16_t[]>(1350 * 1350)) {
    clearHeuristics();
  }

  void clearHeuristics() {
    std::memset(historyTable, 0, sizeof(historyTable));
    std::memset(contHist.get(), 0, 1350 * 1350 * sizeof(int16_t));
    std::memset(follHist.get(), 0, 1350 * 1350 * sizeof(int16_t));
    std::memset(counterMoves, 0, sizeof(counterMoves));
    std::memset(corrHist, 0, sizeof(corrHist));
    std::memset(nonPawnCorrHist, 0, sizeof(nonPawnCorrHist));
    ttAge = 1;
  }

  static inline void updateHist32(int32_t* tbl, int idx, int bonus) {
    int cur = tbl[idx];
    int absB = bonus < 0 ? -bonus : bonus;
    int next = cur + bonus - (cur * absB) / MAX_HIST;
    tbl[idx] = next > MAX_HIST ? MAX_HIST : (next < -MAX_HIST ? -MAX_HIST : next);
  }

  static inline void updateHist16(int16_t* tbl, int idx, int bonus) {
    int cur = tbl[idx];
    int absB = bonus < 0 ? -bonus : bonus;
    int next = cur + bonus - (cur * absB) / MAX_HIST;
    tbl[idx] = static_cast<int16_t>(next > MAX_HIST ? MAX_HIST : (next < -MAX_HIST ? -MAX_HIST : next));
  }

  inline uint64_t computeHash(const int8_t* b, int side) const {
    uint64_t h = (side == -1) ? T.Z_SIDE : 0ULL;
    for (int sq = 0; sq < 90; sq++) {
      int p = b[sq];
      if (p) h ^= T.Z_PIECE[T.PIECE_OFF_90[p + 7] + sq];
    }
    return h;
  }

  void nnueRefreshPersp(int persp, int16_t* outAcc, int32_t* outPsqt = nullptr) const {
    std::memcpy(outAcc, nnue->ftBias, static_cast<size_t>(nnue->hidden) * sizeof(int16_t));
    const bool doPsqt = (nnue->hasPsqt && outPsqt != nullptr);
    if (doPsqt) std::memset(outPsqt, 0, NNUE_MAX_BUCKETS * sizeof(int32_t));
    bool mirror = false;
    int kBucket = nnueKingBucketInfo(persp, persp == 0 ? rKingSq : bKingSq, nnue->folded, mirror);
    for (int i = 0; i < redCount; i++) {
      int sq = redList[i];
      int f = nnueFeatureIdx(persp, kBucket, sq, board[sq], mirror, nnue->includeEnemyKing);
      if (f >= 0) {
        nnue->accAddInPlace(outAcc, f);
        if (doPsqt) nnue->psqtAddInPlace(outPsqt, f);
      }
    }
    for (int i = 0; i < blkCount; i++) {
      int sq = blkList[i];
      int f = nnueFeatureIdx(persp, kBucket, sq, board[sq], mirror, nnue->includeEnemyKing);
      if (f >= 0) {
        nnue->accAddInPlace(outAcc, f);
        if (doPsqt) nnue->psqtAddInPlace(outPsqt, f);
      }
    }
  }

  void nnueRefreshAll() {
    if (!nnue || !nnue->loaded) return;
    nnueRefreshPersp(0, accStack[accPly][0], psqtStack[accPly][0]);
    nnueRefreshPersp(1, accStack[accPly][1], psqtStack[accPly][1]);
    accComputed[accPly][0] = true;
    accComputed[accPly][1] = true;
  }

  inline void nnuePushMove(int from, int to, int piece, int cap) {
    if (!nnue || !nnue->loaded) return;
    accPly++;
    accDelta[accPly] = {static_cast<int16_t>(from), static_cast<int16_t>(to),
                        static_cast<int16_t>(piece), static_cast<int16_t>(cap)};
    accComputed[accPly][0] = false;
    accComputed[accPly][1] = false;
  }

  inline void nnueEnsurePersp(int persp) const {
    if (accComputed[accPly][persp]) return;
    int kPiece = (persp == 0) ? R_KING : -R_KING;
    int cur = accPly;
    while (cur > 0 && !accComputed[cur][persp]) {
      const AccDelta& d = accDelta[cur];
      if (d.piece == kPiece || d.cap == kPiece) {
        nnueRefreshPersp(persp, accStack[accPly][persp], psqtStack[accPly][persp]);
        accComputed[accPly][persp] = true;
        return;
      }
      cur--;
    }
    if (!accComputed[cur][persp]) {
      nnueRefreshPersp(persp, accStack[accPly][persp], psqtStack[accPly][persp]);
      accComputed[accPly][persp] = true;
      return;
    }
    bool mirror = false;
    int kBucket = nnueKingBucketInfo(persp, persp == 0 ? rKingSq : bKingSq, nnue->folded, mirror);
    const bool doPsqt = nnue->hasPsqt;
    for (int s = cur + 1; s <= accPly; s++) {
      const AccDelta& d = accDelta[s];
      int fFrom = nnueFeatureIdx(persp, kBucket, d.from, d.piece, mirror, nnue->includeEnemyKing);
      int fTo   = nnueFeatureIdx(persp, kBucket, d.to, d.piece, mirror, nnue->includeEnemyKing);
      if (fFrom >= 0 && fTo >= 0) {
        if (d.cap != 0) {
          int fCap = nnueFeatureIdx(persp, kBucket, d.to, d.cap, mirror, nnue->includeEnemyKing);
          if (fCap >= 0) {
            nnue->accSubAddSub(accStack[s][persp], accStack[s - 1][persp], fFrom, fTo, fCap);
            if (doPsqt) nnue->psqtSubAddSub(psqtStack[s][persp], psqtStack[s - 1][persp], fFrom, fTo, fCap);
          } else {
            nnue->accSubAdd(accStack[s][persp], accStack[s - 1][persp], fFrom, fTo);
            if (doPsqt) nnue->psqtSubAdd(psqtStack[s][persp], psqtStack[s - 1][persp], fFrom, fTo);
          }
        } else {
          nnue->accSubAdd(accStack[s][persp], accStack[s - 1][persp], fFrom, fTo);
          if (doPsqt) nnue->psqtSubAdd(psqtStack[s][persp], psqtStack[s - 1][persp], fFrom, fTo);
        }
      } else {
        std::memcpy(accStack[s][persp], accStack[s - 1][persp], static_cast<size_t>(nnue->hidden) * sizeof(int16_t));
        if (doPsqt) std::memcpy(psqtStack[s][persp], psqtStack[s - 1][persp], NNUE_MAX_BUCKETS * sizeof(int32_t));
        if (d.cap != 0) {
          int fCap = nnueFeatureIdx(persp, kBucket, d.to, d.cap, mirror, nnue->includeEnemyKing);
          if (fCap >= 0) {
            const int16_t* w = nnue->ftWeight.data() + static_cast<size_t>(fCap) * nnue->hidden;
            for (int i = 0; i < nnue->hidden; i++) accStack[s][persp][i] = static_cast<int16_t>(accStack[s][persp][i] - w[i]);
            if (doPsqt) nnue->psqtSubInPlace(psqtStack[s][persp], fCap);
          }
        }
      }
      accComputed[s][persp] = true;
    }
  }

  void initState(const int8_t* srcBoard) {
    std::memcpy(board, srcBoard, 90);
    std::memset(rowMask, 0, sizeof(rowMask));
    std::memset(colMask, 0, sizeof(colMask));
    std::memset(sqSlot, -1, sizeof(sqSlot));
    redCount = blkCount = 0;
    rKingSq = bKingSq = -1;
    incMg = incEg = incPhase = 0;
    pawnHash = 0;
    nonPawnHash = 0;

    for (int sq = 0; sq < 90; sq++) {
      int p = board[sq];
      if (!p) continue;
      int r = T.SQ_ROW[sq], c = T.SQ_COL[sq];
      rowMask[r] |= static_cast<uint16_t>(1u << c);
      colMask[c] |= static_cast<uint16_t>(1u << r);
      if (p > 0) {
        sqSlot[sq] = static_cast<int8_t>(redCount);
        redList[redCount++] = static_cast<int8_t>(sq);
        if (p == R_KING) rKingSq = sq;
      } else {
        sqSlot[sq] = static_cast<int8_t>(blkCount);
        blkList[blkCount++] = static_cast<int8_t>(sq);
        if (p == -R_KING) bKingSq = sq;
      }
      int idx = T.PIECE_OFF_90[p + 7] + sq;
      incMg += T.MG_PSQT[idx];
      incEg += T.EG_PSQT[idx];
      incPhase += T.PHASE_OFF[p + 7];
      if (p == R_PAWN || p == -R_PAWN) pawnHash ^= T.Z_PIECE[idx];
      else nonPawnHash ^= T.Z_PIECE[idx];
    }
    accPly = 0;
    if (nnue && nnue->loaded) nnueRefreshAll();
  }

  inline int makeMoveList(int from, int to, int piece, int cap) {
    int capSlot = -1;
    if (cap != 0) {
      capSlot = sqSlot[to];
      if (cap > 0) {
        int lastSq = redList[--redCount];
        if (capSlot < redCount) { redList[capSlot] = static_cast<int8_t>(lastSq); sqSlot[lastSq] = static_cast<int8_t>(capSlot); }
      } else {
        int lastSq = blkList[--blkCount];
        if (capSlot < blkCount) { blkList[capSlot] = static_cast<int8_t>(lastSq); sqSlot[lastSq] = static_cast<int8_t>(capSlot); }
      }
    }
    int slot = sqSlot[from];
    if (piece > 0) redList[slot] = static_cast<int8_t>(to);
    else blkList[slot] = static_cast<int8_t>(to);
    sqSlot[to] = static_cast<int8_t>(slot);
    sqSlot[from] = -1;
    if (nnue && nnue->loaded) nnuePushMove(from, to, piece, cap);
    return capSlot;
  }

  inline void unmakeMoveList(int from, int to, int piece, int cap, int capSlot) {
    if (nnue && nnue->loaded && accPly > 0) accPly--;
    int slot = sqSlot[to];
    if (piece > 0) redList[slot] = static_cast<int8_t>(from);
    else blkList[slot] = static_cast<int8_t>(from);
    sqSlot[from] = static_cast<int8_t>(slot);
    if (cap != 0) {
      if (cap > 0) {
        if (capSlot < redCount) {
          int movedSq = redList[capSlot];
          redList[redCount] = static_cast<int8_t>(movedSq);
          sqSlot[movedSq] = static_cast<int8_t>(redCount);
        }
        redList[capSlot] = static_cast<int8_t>(to);
        sqSlot[to] = static_cast<int8_t>(capSlot);
        redCount++;
      } else {
        if (capSlot < blkCount) {
          int movedSq = blkList[capSlot];
          blkList[blkCount] = static_cast<int8_t>(movedSq);
          sqSlot[movedSq] = static_cast<int8_t>(blkCount);
        }
        blkList[capSlot] = static_cast<int8_t>(to);
        sqSlot[to] = static_cast<int8_t>(capSlot);
        blkCount++;
      }
    } else {
      sqSlot[to] = -1;
    }
  }

  // O(1) rotated-bitboard palace-specialized check detector
  inline bool isInCheckFast(int side) const {
    int ksq = (side == 1) ? rKingSq : bKingSq;
    if (ksq == -1) return true;
    int kr = T.SQ_ROW[ksq], kc = T.SQ_COL[ksq];
    int opp = -side;
    int oppRook = opp * R_ROOK, oppCan = opp * R_CANNON, oppKing = opp * R_KING;

    // Column check
    int ck = (kr << 10) + colMask[kc];
    int u1 = T.COL_UP1[ck];
    if (u1 != -1) {
      int p = board[(u1 << 3) + u1 + kc];
      if (p == oppRook || p == oppKing) return true;
      int u2 = T.COL_UP2[ck];
      if (u2 != -1 && board[(u2 << 3) + u2 + kc] == oppCan) return true;
    }
    int d1 = T.COL_DN1[ck];
    if (d1 != -1) {
      int p = board[(d1 << 3) + d1 + kc];
      if (p == oppRook || p == oppKing) return true;
      int d2 = T.COL_DN2[ck];
      if (d2 != -1 && board[(d2 << 3) + d2 + kc] == oppCan) return true;
    }
    // Row check
    int rk = (kc << 9) + rowMask[kr];
    int rb = ksq - kc;
    int l1 = T.ROW_L1[rk];
    if (l1 != -1) {
      if (board[rb + l1] == oppRook) return true;
      int l2 = T.ROW_L2[rk];
      if (l2 != -1 && board[rb + l2] == oppCan) return true;
    }
    int r1 = T.ROW_R1[rk];
    if (r1 != -1) {
      if (board[rb + r1] == oppRook) return true;
      int r2 = T.ROW_R2[rk];
      if (r2 != -1 && board[rb + r2] == oppCan) return true;
    }
    // Horse check (precomputed reverse attackers)
    int oppHorse = opp * R_HORSE;
    int hcnt = T.H_ATT_CNT[ksq];
    for (int k = 0; k < hcnt; k++) {
      if (board[T.H_ATT_FROM[ksq][k]] == oppHorse && board[T.H_ATT_LEG[ksq][k]] == 0) return true;
    }
    // Pawn check (palace kc is always 3..5, so ksq-1 and ksq+1 never wrap!)
    int oppPawn = opp * R_PAWN;
    if (side == 1) {
      if (board[ksq - 9] == oppPawn) return true;
    } else {
      if (board[ksq + 9] == oppPawn) return true;
    }
    if (board[ksq - 1] == oppPawn || board[ksq + 1] == oppPawn) return true;
    return false;
  }

  // O(1) rotated-bitboard general square attacker check (for SEE-lite badCapDemote)
  inline bool isSquareAttackedBy(int sq, int attSide) const {
    int r = T.SQ_ROW[sq], c = T.SQ_COL[sq];
    int aRook = attSide * R_ROOK, aCan = attSide * R_CANNON;
    int ck = (r << 10) + colMask[c];
    int u1 = T.COL_UP1[ck];
    if (u1 != -1) {
      if (board[(u1 << 3) + u1 + c] == aRook) return true;
      int u2 = T.COL_UP2[ck];
      if (u2 != -1 && board[(u2 << 3) + u2 + c] == aCan) return true;
    }
    int d1 = T.COL_DN1[ck];
    if (d1 != -1) {
      if (board[(d1 << 3) + d1 + c] == aRook) return true;
      int d2 = T.COL_DN2[ck];
      if (d2 != -1 && board[(d2 << 3) + d2 + c] == aCan) return true;
    }
    int rk = (c << 9) + rowMask[r];
    int rb = sq - c;
    int l1 = T.ROW_L1[rk];
    if (l1 != -1) {
      if (board[rb + l1] == aRook) return true;
      int l2 = T.ROW_L2[rk];
      if (l2 != -1 && board[rb + l2] == aCan) return true;
    }
    int r1 = T.ROW_R1[rk];
    if (r1 != -1) {
      if (board[rb + r1] == aRook) return true;
      int r2 = T.ROW_R2[rk];
      if (r2 != -1 && board[rb + r2] == aCan) return true;
    }
    int aHorse = attSide * R_HORSE;
    int hcnt = T.H_ATT_CNT[sq];
    for (int k = 0; k < hcnt; k++) {
      if (board[T.H_ATT_FROM[sq][k]] == aHorse && board[T.H_ATT_LEG[sq][k]] == 0) return true;
    }
    int aPawn = attSide * R_PAWN;
    if (attSide == 1) {
      if (r < 9 && board[sq + 9] == aPawn) return true;
      if (r <= 4) {
        if (c > 0 && board[sq - 1] == aPawn) return true;
        if (c < 8 && board[sq + 1] == aPawn) return true;
      }
    } else {
      if (r > 0 && board[sq - 9] == aPawn) return true;
      if (r >= 5) {
        if (c > 0 && board[sq - 1] == aPawn) return true;
        if (c < 8 && board[sq + 1] == aPawn) return true;
      }
    }
    // King / Advisor / Elephant defenders
    int aKing = attSide * R_KING, aAdv = attSide * R_ADV, aEle = attSide * R_ELE;
    int kcnt = T.K_CNT[sq];
    for (int k = 0; k < kcnt; k++) if (board[T.K_TO[sq][k]] == aKing) return true;
    int acnt = T.A_CNT[sq];
    for (int k = 0; k < acnt; k++) if (board[T.A_TO[sq][k]] == aAdv) return true;
    int ecnt = T.E_CNT[sq];
    for (int k = 0; k < ecnt; k++) {
      if (board[T.E_TO[sq][k]] == aEle && board[T.E_EYE[sq][k]] == 0) return true;
    }
    return false;
  }

  // ============================================================================
  // Fast Zero-Allocation Rotated-Bitboard Static Exchange Evaluation (SEE)
  // ============================================================================
  static constexpr int SEE_VAL[8] = {0, 10000, 120, 120, 270, 600, 285, 70};

  inline int findLeastValuableAttacker(int sq, int attSide, const uint16_t rM[10], const uint16_t cM[9], const uint8_t rem[90], int& attTypeOut) const {
    int r = T.SQ_ROW[sq], c = T.SQ_COL[sq];
    // 1. Pawn (70)
    int aPawn = attSide * R_PAWN;
    if (attSide == 1) {
      if (r < 9 && !rem[sq + 9] && board[sq + 9] == aPawn) { attTypeOut = R_PAWN; return sq + 9; }
      if (r <= 4) {
        if (c > 0 && !rem[sq - 1] && board[sq - 1] == aPawn) { attTypeOut = R_PAWN; return sq - 1; }
        if (c < 8 && !rem[sq + 1] && board[sq + 1] == aPawn) { attTypeOut = R_PAWN; return sq + 1; }
      }
    } else {
      if (r > 0 && !rem[sq - 9] && board[sq - 9] == aPawn) { attTypeOut = R_PAWN; return sq - 9; }
      if (r >= 5) {
        if (c > 0 && !rem[sq - 1] && board[sq - 1] == aPawn) { attTypeOut = R_PAWN; return sq - 1; }
        if (c < 8 && !rem[sq + 1] && board[sq + 1] == aPawn) { attTypeOut = R_PAWN; return sq + 1; }
      }
    }
    // 2. Advisor (120)
    int aAdv = attSide * R_ADV;
    int acnt = T.A_CNT[sq];
    for (int k = 0; k < acnt; k++) {
      int f = T.A_TO[sq][k];
      if (!rem[f] && board[f] == aAdv) { attTypeOut = R_ADV; return f; }
    }
    // 3. Elephant (120)
    int aEle = attSide * R_ELE;
    int ecnt = T.E_CNT[sq];
    for (int k = 0; k < ecnt; k++) {
      int f = T.E_TO[sq][k], eye = T.E_EYE[sq][k];
      if (!rem[f] && board[f] == aEle && (rem[eye] || board[eye] == 0)) { attTypeOut = R_ELE; return f; }
    }
    // 4. Horse (270)
    int aHorse = attSide * R_HORSE;
    int hcnt = T.H_ATT_CNT[sq];
    for (int k = 0; k < hcnt; k++) {
      int f = T.H_ATT_FROM[sq][k], leg = T.H_ATT_LEG[sq][k];
      if (!rem[f] && board[f] == aHorse && (rem[leg] || board[leg] == 0)) { attTypeOut = R_HORSE; return f; }
    }
    // 5. Cannon (285) via rotated bitboard O(1) lookup (supports x-rays!)
    int aCan = attSide * R_CANNON;
    int ck = (r << 10) + cM[c];
    int u2 = T.COL_UP2[ck];
    if (u2 != -1) { int f = (u2 << 3) + u2 + c; if (!rem[f] && board[f] == aCan) { attTypeOut = R_CANNON; return f; } }
    int d2 = T.COL_DN2[ck];
    if (d2 != -1) { int f = (d2 << 3) + d2 + c; if (!rem[f] && board[f] == aCan) { attTypeOut = R_CANNON; return f; } }
    int rk = (c << 9) + rM[r];
    int rb = sq - c;
    int l2 = T.ROW_L2[rk];
    if (l2 != -1) { int f = rb + l2; if (!rem[f] && board[f] == aCan) { attTypeOut = R_CANNON; return f; } }
    int r2 = T.ROW_R2[rk];
    if (r2 != -1) { int f = rb + r2; if (!rem[f] && board[f] == aCan) { attTypeOut = R_CANNON; return f; } }

    // 6. Rook (600) via rotated bitboard O(1) lookup (supports x-rays!)
    int aRook = attSide * R_ROOK;
    int u1 = T.COL_UP1[ck];
    if (u1 != -1) { int f = (u1 << 3) + u1 + c; if (!rem[f] && board[f] == aRook) { attTypeOut = R_ROOK; return f; } }
    int d1 = T.COL_DN1[ck];
    if (d1 != -1) { int f = (d1 << 3) + d1 + c; if (!rem[f] && board[f] == aRook) { attTypeOut = R_ROOK; return f; } }
    int l1 = T.ROW_L1[rk];
    if (l1 != -1) { int f = rb + l1; if (!rem[f] && board[f] == aRook) { attTypeOut = R_ROOK; return f; } }
    int r1 = T.ROW_R1[rk];
    if (r1 != -1) { int f = rb + r1; if (!rem[f] && board[f] == aRook) { attTypeOut = R_ROOK; return f; } }

    // 7. King (10000)
    int aKing = attSide * R_KING;
    int kcnt = T.K_CNT[sq];
    for (int k = 0; k < kcnt; k++) {
      int f = T.K_TO[sq][k];
      if (!rem[f] && board[f] == aKing) { attTypeOut = R_KING; return f; }
    }
    return -1;
  }

  // Exact fast SEE threshold check (matches Stockfish negamax SEE semantics)
  inline bool seeGE(int from, int to, int threshold) const {
    int cap = board[to];
    int att = board[from];
    int capType = std::abs(cap);
    int attType = std::abs(att);
    int balance = SEE_VAL[capType] - threshold;
    if (balance < 0) return false;
    balance -= SEE_VAL[attType];
    if (balance >= 0) return true;

    uint16_t rM[10], cM[9];
    std::memcpy(rM, rowMask, sizeof(rM));
    std::memcpy(cM, colMask, sizeof(cM));
    uint8_t rem[90]{};

    rem[from] = 1;
    int rf = T.SQ_ROW[from], cf = T.SQ_COL[from];
    rM[rf] ^= static_cast<uint16_t>(1u << cf);
    cM[cf] ^= static_cast<uint16_t>(1u << rf);

    int stm = (att > 0) ? -1 : 1;
    int res = 1;

    while (true) {
      int nextType = 0;
      int attSq = findLeastValuableAttacker(to, stm, rM, cM, rem, nextType);
      if (attSq == -1) break;

      rem[attSq] = 1;
      int ar = T.SQ_ROW[attSq], ac = T.SQ_COL[attSq];
      rM[ar] ^= static_cast<uint16_t>(1u << ac);
      cM[ac] ^= static_cast<uint16_t>(1u << ar);

      res ^= 1;
      balance = -balance - 1 - SEE_VAL[nextType];
      if (balance >= 0) {
        if (nextType == R_KING) {
          int dummy = 0;
          if (findLeastValuableAttacker(to, -stm, rM, cM, rem, dummy) != -1) res ^= 1;
        }
        break;
      }
      stm = -stm;
    }
    return res != 0;
  }

  // Reference naive full-board-scan SEE for exact unit equivalence testing
  int seeReference(int from, int to) const {
    int8_t b[90];
    std::memcpy(b, board, 90);
    int cap = b[to], att = b[from];
    int gain[32];
    int d = 0;
    gain[0] = SEE_VAL[std::abs(cap)];
    b[to] = static_cast<int8_t>(att);
    b[from] = 0;
    int curVal = SEE_VAL[std::abs(att)];
    int stm = (att > 0) ? -1 : 1;

    auto findLVA = [&](int side, int& outType) -> int {
      int r = T.SQ_ROW[to], c = T.SQ_COL[to];
      int bestSq = -1, bestV = 999999, bestT = 0;
      for (int f = 0; f < 90; f++) {
        int p = b[f];
        if (p * side <= 0 || f == to) continue;
        int pt = std::abs(p);
        if (SEE_VAL[pt] >= bestV) continue;
        int fr = T.SQ_ROW[f], fc = T.SQ_COL[f];
        bool hits = false;
        if (pt == R_PAWN) {
          if (side == 1) hits = (fr - 1 == r && fc == c) || (fr <= 4 && fr == r && std::abs(fc - c) == 1);
          else hits = (fr + 1 == r && fc == c) || (fr >= 5 && fr == r && std::abs(fc - c) == 1);
        } else if (pt == R_ADV) {
          for (int k = 0; k < T.A_CNT[to]; k++) if (T.A_TO[to][k] == f) hits = true;
        } else if (pt == R_ELE) {
          for (int k = 0; k < T.E_CNT[to]; k++) if (T.E_TO[to][k] == f && b[T.E_EYE[to][k]] == 0) hits = true;
        } else if (pt == R_HORSE) {
          for (int k = 0; k < T.H_ATT_CNT[to]; k++) if (T.H_ATT_FROM[to][k] == f && b[T.H_ATT_LEG[to][k]] == 0) hits = true;
        } else if (pt == R_KING) {
          for (int k = 0; k < T.K_CNT[to]; k++) if (T.K_TO[to][k] == f) hits = true;
        } else if (pt == R_ROOK || pt == R_CANNON) {
          if (fr == r || fc == c) {
            int dr = (r > fr) ? 1 : (r < fr ? -1 : 0);
            int dc = (c > fc) ? 1 : (c < fc ? -1 : 0);
            int between = 0;
            int rr = fr + dr, cc = fc + dc;
            while (rr != r || cc != c) {
              if (b[rr * 9 + cc] != 0) between++;
              rr += dr; cc += dc;
            }
            hits = (pt == R_ROOK) ? (between == 0) : (between == 1);
          }
        }
        if (hits) { bestV = SEE_VAL[pt]; bestSq = f; bestT = pt; }
      }
      outType = bestT;
      return bestSq;
    };

    while (d < 31) {
      int nt = 0;
      int f = findLVA(stm, nt);
      if (f == -1) break;
      d++;
      gain[d] = curVal - gain[d - 1];
      b[to] = b[f];
      b[f] = 0;
      curVal = SEE_VAL[nt];
      stm = -stm;
    }
    while (--d >= 0) gain[d] = -std::max(-gain[d], gain[d + 1]);
    return gain[0];
  }

  // Monomorphic move generators
  int genAllMoves(int side, int offset) {
    int count = 0;
    const int8_t* list = (side == 1) ? redList : blkList;
    int len = (side == 1) ? redCount : blkCount;
    for (int idx = 0; idx < len; idx++) {
      int sq = list[idx];
      int p = board[sq];
      int type = p > 0 ? p : -p;
      int r = T.SQ_ROW[sq], c = T.SQ_COL[sq];
      uint16_t mBase = static_cast<uint16_t>(sq << 7);

      if (type == R_ROOK) {
        for (int nsq = sq - 9; nsq >= 0; nsq -= 9) {
          int t = board[nsq];
          if (t == 0) moveStack[offset + count++] = mBase | nsq;
          else { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; }
        }
        for (int nsq = sq + 9; nsq < 90; nsq += 9) {
          int t = board[nsq];
          if (t == 0) moveStack[offset + count++] = mBase | nsq;
          else { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; }
        }
        int rMin = sq - c, rMax = rMin + 8;
        for (int nsq = sq - 1; nsq >= rMin; nsq--) {
          int t = board[nsq];
          if (t == 0) moveStack[offset + count++] = mBase | nsq;
          else { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; }
        }
        for (int nsq = sq + 1; nsq <= rMax; nsq++) {
          int t = board[nsq];
          if (t == 0) moveStack[offset + count++] = mBase | nsq;
          else { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; }
        }
      } else if (type == R_CANNON) {
        int nsq = sq - 9;
        for (; nsq >= 0; nsq -= 9) { if (board[nsq] == 0) moveStack[offset + count++] = mBase | nsq; else break; }
        for (nsq -= 9; nsq >= 0; nsq -= 9) { int t = board[nsq]; if (t != 0) { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; } }

        nsq = sq + 9;
        for (; nsq < 90; nsq += 9) { if (board[nsq] == 0) moveStack[offset + count++] = mBase | nsq; else break; }
        for (nsq += 9; nsq < 90; nsq += 9) { int t = board[nsq]; if (t != 0) { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; } }

        int rMin = sq - c, rMax = rMin + 8;
        nsq = sq - 1;
        for (; nsq >= rMin; nsq--) { if (board[nsq] == 0) moveStack[offset + count++] = mBase | nsq; else break; }
        for (nsq--; nsq >= rMin; nsq--) { int t = board[nsq]; if (t != 0) { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; } }

        nsq = sq + 1;
        for (; nsq <= rMax; nsq++) { if (board[nsq] == 0) moveStack[offset + count++] = mBase | nsq; else break; }
        for (nsq++; nsq <= rMax; nsq++) { int t = board[nsq]; if (t != 0) { if ((t ^ p) < 0) moveStack[offset + count++] = mBase | nsq; break; } }
      } else if (type == R_HORSE) {
        int hcnt = T.H_CNT[sq];
        for (int k = 0; k < hcnt; k++) {
          if (board[T.H_LEG[sq][k]] == 0) {
            int nsq = T.H_TO[sq][k];
            int t = board[nsq];
            if (t == 0 || (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
          }
        }
      } else if (type == R_PAWN) {
        if (side == 1) {
          if (r > 0) { int nsq = sq - 9; if (board[nsq] <= 0) moveStack[offset + count++] = mBase | nsq; }
          if (r <= 4) {
            if (c > 0 && board[sq - 1] <= 0) moveStack[offset + count++] = mBase | (sq - 1);
            if (c < 8 && board[sq + 1] <= 0) moveStack[offset + count++] = mBase | (sq + 1);
          }
        } else {
          if (r < 9) { int nsq = sq + 9; if (board[nsq] >= 0) moveStack[offset + count++] = mBase | nsq; }
          if (r >= 5) {
            if (c > 0 && board[sq - 1] >= 0) moveStack[offset + count++] = mBase | (sq - 1);
            if (c < 8 && board[sq + 1] >= 0) moveStack[offset + count++] = mBase | (sq + 1);
          }
        }
      } else if (type == R_KING) {
        int kcnt = T.K_CNT[sq];
        for (int k = 0; k < kcnt; k++) {
          int nsq = T.K_TO[sq][k], t = board[nsq];
          if (t == 0 || (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
        }
      } else if (type == R_ADV) {
        int acnt = T.A_CNT[sq];
        for (int k = 0; k < acnt; k++) {
          int nsq = T.A_TO[sq][k], t = board[nsq];
          if (t == 0 || (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
        }
      } else { // R_ELE
        int ecnt = T.E_CNT[sq];
        for (int k = 0; k < ecnt; k++) {
          if (board[T.E_EYE[sq][k]] == 0) {
            int nsq = T.E_TO[sq][k], t = board[nsq];
            if (t == 0 || (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
          }
        }
      }
    }
    return count;
  }

  // O(1) rotated-bitboard captures-only generator for QSearch!
  int genCaptures(int side, int offset) {
    int count = 0;
    const int8_t* list = (side == 1) ? redList : blkList;
    int len = (side == 1) ? redCount : blkCount;
    for (int idx = 0; idx < len; idx++) {
      int sq = list[idx];
      int p = board[sq];
      int type = p > 0 ? p : -p;
      int r = T.SQ_ROW[sq], c = T.SQ_COL[sq];
      uint16_t mBase = static_cast<uint16_t>(sq << 7);

      if (type == R_ROOK) {
        int ck = (r << 10) + colMask[c];
        int u1 = T.COL_UP1[ck]; if (u1 != -1) { int nsq = (u1 << 3) + u1 + c; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
        int d1 = T.COL_DN1[ck]; if (d1 != -1) { int nsq = (d1 << 3) + d1 + c; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
        int rk = (c << 9) + rowMask[r], rb = sq - c;
        int l1 = T.ROW_L1[rk]; if (l1 != -1) { int nsq = rb + l1; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
        int r1 = T.ROW_R1[rk]; if (r1 != -1) { int nsq = rb + r1; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
      } else if (type == R_CANNON) {
        int ck = (r << 10) + colMask[c];
        int u2 = T.COL_UP2[ck]; if (u2 != -1) { int nsq = (u2 << 3) + u2 + c; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
        int d2 = T.COL_DN2[ck]; if (d2 != -1) { int nsq = (d2 << 3) + d2 + c; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
        int rk = (c << 9) + rowMask[r], rb = sq - c;
        int l2 = T.ROW_L2[rk]; if (l2 != -1) { int nsq = rb + l2; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
        int r2 = T.ROW_R2[rk]; if (r2 != -1) { int nsq = rb + r2; if ((board[nsq] ^ p) < 0) moveStack[offset + count++] = mBase | nsq; }
      } else if (type == R_HORSE) {
        int hcnt = T.H_CNT[sq];
        for (int k = 0; k < hcnt; k++) {
          if (board[T.H_LEG[sq][k]] == 0) {
            int nsq = T.H_TO[sq][k];
            int t = board[nsq];
            if (t != 0 && (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
          }
        }
      } else if (type == R_PAWN) {
        if (side == 1) {
          if (r > 0 && board[sq - 9] < 0) moveStack[offset + count++] = mBase | (sq - 9);
          if (r <= 4) {
            if (c > 0 && board[sq - 1] < 0) moveStack[offset + count++] = mBase | (sq - 1);
            if (c < 8 && board[sq + 1] < 0) moveStack[offset + count++] = mBase | (sq + 1);
          }
        } else {
          if (r < 9 && board[sq + 9] > 0) moveStack[offset + count++] = mBase | (sq + 9);
          if (r >= 5) {
            if (c > 0 && board[sq - 1] > 0) moveStack[offset + count++] = mBase | (sq - 1);
            if (c < 8 && board[sq + 1] > 0) moveStack[offset + count++] = mBase | (sq + 1);
          }
        }
      } else if (type == R_KING) {
        int kcnt = T.K_CNT[sq];
        for (int k = 0; k < kcnt; k++) {
          int nsq = T.K_TO[sq][k], t = board[nsq];
          if (t != 0 && (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
        }
      } else if (type == R_ADV) {
        int acnt = T.A_CNT[sq];
        for (int k = 0; k < acnt; k++) {
          int nsq = T.A_TO[sq][k], t = board[nsq];
          if (t != 0 && (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
        }
      } else {
        int ecnt = T.E_CNT[sq];
        for (int k = 0; k < ecnt; k++) {
          if (board[T.E_EYE[sq][k]] == 0) {
            int nsq = T.E_TO[sq][k], t = board[nsq];
            if (t != 0 && (t ^ p) < 0) moveStack[offset + count++] = mBase | nsq;
          }
        }
      }
    }
    return count;
  }

  // Exact v30 evaluation
  int evaluate(int side) const {
    if (nnue && nnue->loaded) {
      nnueEnsurePersp(0);
      nnueEnsurePersp(1);
      int stm = (side == 1) ? 0 : 1;
      int bucket = nnueOutputBucket(redCount + blkCount, nnue->numBuckets);
      int sc = nnue->evaluateFromAcc(accStack[accPly][stm], accStack[accPly][stm ^ 1], bucket, psqtStack[accPly][stm], psqtStack[accPly][stm ^ 1]);
      return std::clamp(sc, -MATE_SCORE + 1000, MATE_SCORE - 1000);
    }
    int phase = incPhase > 32 ? 32 : incPhase;
    int score = ((incMg * phase + incEg * (32 - phase)) >> 5);

    int rAdv = 0, bAdv = 0, rEle = 0, bEle = 0, rRook = 0, bRook = 0, rCan = 0, bCan = 0, rHorse = 0, bHorse = 0;
    int rPawnFiles = 0, bPawnFiles = 0;
    int redAtkUnits = 0, blkAtkUnits = 0, rRF0 = 0, rRF1 = 0, bRF0 = 0, bRF1 = 0;

    for (int i = 0; i < redCount; i++) {
      int sq = redList[i], p = board[sq], r = T.SQ_ROW[sq], c = T.SQ_COL[sq];
      if (p == R_PAWN) {
        rPawnFiles |= (1 << c);
        if (r <= 3 && c >= 2 && c <= 6) redAtkUnits += 1;
        if (r >= 1 && r <= 4 && c < 8 && board[sq + 1] == R_PAWN) score += 24;
      } else if (p == R_ROOK) {
        rRook++;
        int fb = 1 << c;
        if (r <= 3) redAtkUnits += 2;
        if (rRF0 == 0) rRF0 = fb; else rRF1 = fb;
        int cKey = (r << 10) + colMask[c], rKey = (c << 9) + rowMask[r];
        int u1 = T.COL_UP1[cKey], d1 = T.COL_DN1[cKey], l1 = T.ROW_L1[rKey], r1 = T.ROW_R1[rKey];
        int mob = (u1 == -1 ? r : r - u1 - 1) + (d1 == -1 ? 9 - r : d1 - r - 1)
                + (l1 == -1 ? c : c - l1 - 1) + (r1 == -1 ? 8 - c : r1 - c - 1);
        score += (mob - 8) * 3;
      } else if (p == R_HORSE) {
        rHorse++;
        if (r <= 3 && c >= 2 && c <= 6) redAtkUnits += 1;
        int freeLegs = 0;
        if (r >= 2 && board[sq - 9] == 0) freeLegs++;
        if (r <= 7 && board[sq + 9] == 0) freeLegs++;
        if (c >= 2 && board[sq - 1] == 0) freeLegs++;
        if (c <= 6 && board[sq + 1] == 0) freeLegs++;
        score += HORSE_LEG_BONUS[freeLegs];
      } else if (p == R_CANNON) {
        rCan++;
        if ((c >= 3 && c <= 5) || r <= 3) redAtkUnits += 1;
      } else if (p == R_ADV) rAdv++;
      else if (p == R_ELE) rEle++;
    }

    for (int i = 0; i < blkCount; i++) {
      int sq = blkList[i], t = -board[sq], r = T.SQ_ROW[sq], c = T.SQ_COL[sq];
      if (t == R_PAWN) {
        bPawnFiles |= (1 << c);
        if (r >= 6 && c >= 2 && c <= 6) blkAtkUnits += 1;
        if (r >= 5 && r <= 8 && c < 8 && board[sq + 1] == -R_PAWN) score -= 24;
      } else if (t == R_ROOK) {
        bRook++;
        int fb = 1 << c;
        if (r >= 6) blkAtkUnits += 2;
        if (bRF0 == 0) bRF0 = fb; else bRF1 = fb;
        int cKey = (r << 10) + colMask[c], rKey = (c << 9) + rowMask[r];
        int u1 = T.COL_UP1[cKey], d1 = T.COL_DN1[cKey], l1 = T.ROW_L1[rKey], r1 = T.ROW_R1[rKey];
        int mob = (u1 == -1 ? r : r - u1 - 1) + (d1 == -1 ? 9 - r : d1 - r - 1)
                + (l1 == -1 ? c : c - l1 - 1) + (r1 == -1 ? 8 - c : r1 - c - 1);
        score -= (mob - 8) * 3;
      } else if (t == R_HORSE) {
        bHorse++;
        if (r >= 6 && c >= 2 && c <= 6) blkAtkUnits += 1;
        int freeLegs = 0;
        if (r >= 2 && board[sq - 9] == 0) freeLegs++;
        if (r <= 7 && board[sq + 9] == 0) freeLegs++;
        if (c >= 2 && board[sq - 1] == 0) freeLegs++;
        if (c <= 6 && board[sq + 1] == 0) freeLegs++;
        score -= HORSE_LEG_BONUS[freeLegs];
      } else if (t == R_CANNON) {
        bCan++;
        if ((c >= 3 && c <= 5) || r >= 6) blkAtkUnits += 1;
      } else if (t == R_ADV) bAdv++;
      else if (t == R_ELE) bEle++;
    }

    if (rAdv == 2 && rEle == 2) score += 28;
    if (bAdv == 2 && bEle == 2) score -= 28;
    if (rAdv < 2 && bRook > 0) score -= (2 - rAdv) * 26 * bRook;
    if (bAdv < 2 && rRook > 0) score += (2 - bAdv) * 26 * rRook;
    if (rEle < 2 && bCan > 0)  score -= (2 - rEle) * 18 * bCan;
    if (bEle < 2 && rCan > 0)  score += (2 - bEle) * 18 * rCan;

    int rAtk = redAtkUnits > 6 ? 6 : redAtkUnits;
    int bAtk = blkAtkUnits > 6 ? 6 : blkAtkUnits;
    score += ATK_SCALE[rAtk] + (rAtk >= 2 ? (4 - bAdv - bEle) * 14 : 0);
    score -= ATK_SCALE[bAtk] + (bAtk >= 2 ? (4 - rAdv - rEle) * 14 : 0);

    if (rRF0 && !(rRF0 & rPawnFiles)) score += (rRF0 & bPawnFiles) ? 10 : 20;
    if (rRF1 && !(rRF1 & rPawnFiles)) score += (rRF1 & bPawnFiles) ? 10 : 20;
    if (bRF0 && !(bRF0 & bPawnFiles)) score -= (bRF0 & rPawnFiles) ? 10 : 20;
    if (bRF1 && !(bRF1 & bPawnFiles)) score -= (bRF1 & rPawnFiles) ? 10 : 20;

    if (rRook == 2) score += 26;
    if (bRook == 2) score -= 26;
    if (rHorse == 2) score += (((32 - phase) * 28) >> 5);
    if (bHorse == 2) score -= (((32 - phase) * 28) >> 5);
    if (rCan == 2) score += ((phase * 24) >> 5);
    if (bCan == 2) score -= ((phase * 24) >> 5);
    if (rRook > 0 && rHorse > 0 && rCan > 0) score += 20;
    if (bRook > 0 && bHorse > 0 && bCan > 0) score -= 20;

    if (bKingSq != -1) {
      int bkc = T.SQ_COL[bKingSq];
      int ck = (T.SQ_ROW[bKingSq] << 10) + colMask[bkc];
      int d1 = T.COL_DN1[ck];
      if (d1 != -1) {
        int p1 = board[(d1 << 3) + d1 + bkc];
        if (p1 == R_CANNON) score += (bkc == 4 ? 95 : 42);
        else if (p1 == R_ROOK) score += 24;
        else { int d2 = T.COL_DN2[ck]; if (d2 != -1 && board[(d2 << 3) + d2 + bkc] == R_CANNON) score += (bkc == 4 ? 36 : 18); }
      }
    }
    if (rKingSq != -1) {
      int rkc = T.SQ_COL[rKingSq];
      int ck = (T.SQ_ROW[rKingSq] << 10) + colMask[rkc];
      int u1 = T.COL_UP1[ck];
      if (u1 != -1) {
        int p1 = board[(u1 << 3) + u1 + rkc];
        if (p1 == -R_CANNON) score -= (rkc == 4 ? 95 : 42);
        else if (p1 == -R_ROOK) score -= 24;
        else { int u2 = T.COL_UP2[ck]; if (u2 != -1 && board[(u2 << 3) + u2 + rkc] == -R_CANNON) score -= (rkc == 4 ? 36 : 18); }
      }
    }

    score += (side == 1 ? 22 : -22);
    return side == 1 ? score : -score;
  }

  inline void scoreCaptures(int offset, int count) {
    for (int i = 0; i < count; i++) {
      uint16_t m = moveStack[offset + i];
      int from = m >> 7, to = m & 0x7f;
      scoreStack[offset + i] = 1000000 + T.BASE_VAL_OFF[board[to] + 7] * 16 - T.BASE_VAL_OFF[board[from] + 7];
    }
  }

  inline void scoreMoveList(int offset, int count, uint16_t ttBest, int ply, int prevKey, int side, int prev2Key = -1) {
    uint16_t k1 = ply < MAX_PLY ? killer1[ply] : 0;
    uint16_t k2 = ply < MAX_PLY ? killer2[ply] : 0;
    uint16_t cm = prevKey >= 0 ? counterMoves[prevKey] : 0;
    int chBase = prevKey >= 0 ? prevKey * 1350 : -1;
    int fhBase = (cfg.v34Search && prev2Key >= 0) ? prev2Key * 1350 : -1;
    int oppSide = -side;

    for (int i = 0; i < count; i++) {
      uint16_t m = moveStack[offset + i];
      if (m == ttBest) { scoreStack[offset + i] = 2000000; continue; }
      int from = m >> 7, to = m & 0x7f;
      int cap = board[to], att = board[from];
      if (cap != 0) {
        int vVal = T.BASE_VAL_OFF[cap + 7], aVal = T.BASE_VAL_OFF[att + 7];
        bool badCap = cfg.fastSEE
          ? !seeGE(from, to, 0)
          : ((aVal > vVal + 80) && isSquareAttackedBy(to, oppSide));
        scoreStack[offset + i] = (badCap ? 120000 : 1000000) + vVal * 16 - aVal;
      } else if (m == k1) scoreStack[offset + i] = 900000;
      else if (m == k2) scoreStack[offset + i] = 850000;
      else if (m == cm) scoreStack[offset + i] = 820000;
      else {
        int curK = T.PIECE_OFF_90[att + 7] + to;
        scoreStack[offset + i] = historyTable[curK] + (chBase >= 0 ? contHist[chBase + curK] : 0) + (fhBase >= 0 ? follHist[fhBase + curK] : 0);
      }
    }
  }

  inline uint16_t pickBestMove(int offset, int start, int count) {
    int bestIdx = start;
    int32_t bestSc = scoreStack[offset + start];
    if (bestSc >= 2000000) return moveStack[offset + start];
    for (int i = start + 1; i < count; i++) {
      int32_t sc = scoreStack[offset + i];
      if (sc > bestSc) {
        bestSc = sc; bestIdx = i;
        if (sc >= 2000000) break;
      }
    }
    if (bestIdx != start) {
      std::swap(moveStack[offset + start], moveStack[offset + bestIdx]);
      std::swap(scoreStack[offset + start], scoreStack[offset + bestIdx]);
    }
    return moveStack[offset + start];
  }

  inline void checkTime() {
    if ((nodes & 4095) == 0) {
      if ((stopFlag && stopFlag->load(std::memory_order_relaxed)) ||
          std::chrono::steady_clock::now() >= deadline) {
        aborted = true;
      }
    }
  }

  // O(1) exact pseudo-legality check for hoisted TT move (prevents hash-collision bugs)
  inline bool isPseudoLegal(int side, uint16_t m) const {
    if (m == 0) return false;
    int from = m >> 7, to = m & 0x7f;
    if (from >= 90 || to >= 90 || from == to) return false;
    int p = board[from];
    if (p * side <= 0) return false;
    int cap = board[to];
    if (cap * side > 0) return false;
    int type = p > 0 ? p : -p;
    int rf = T.SQ_ROW[from], cf = T.SQ_COL[from];
    int rt = T.SQ_ROW[to], ct = T.SQ_COL[to];

    if (type == R_ROOK) {
      if (rf == rt) {
        int rk = (cf << 9) + rowMask[rf];
        if (ct < cf) {
          int l1 = T.ROW_L1[rk];
          return cap != 0 ? (l1 == ct) : (l1 == -1 || l1 < ct);
        } else {
          int r1 = T.ROW_R1[rk];
          return cap != 0 ? (r1 == ct) : (r1 == -1 || r1 > ct);
        }
      } else if (cf == ct) {
        int ck = (rf << 10) + colMask[cf];
        if (rt < rf) {
          int u1 = T.COL_UP1[ck];
          return cap != 0 ? (u1 == rt) : (u1 == -1 || u1 < rt);
        } else {
          int d1 = T.COL_DN1[ck];
          return cap != 0 ? (d1 == rt) : (d1 == -1 || d1 > rt);
        }
      }
      return false;
    }
    if (type == R_CANNON) {
      if (rf == rt) {
        int rk = (cf << 9) + rowMask[rf];
        if (ct < cf) {
          if (cap == 0) { int l1 = T.ROW_L1[rk]; return l1 == -1 || l1 < ct; }
          return T.ROW_L2[rk] == ct;
        } else {
          if (cap == 0) { int r1 = T.ROW_R1[rk]; return r1 == -1 || r1 > ct; }
          return T.ROW_R2[rk] == ct;
        }
      } else if (cf == ct) {
        int ck = (rf << 10) + colMask[cf];
        if (rt < rf) {
          if (cap == 0) { int u1 = T.COL_UP1[ck]; return u1 == -1 || u1 < rt; }
          return T.COL_UP2[ck] == rt;
        } else {
          if (cap == 0) { int d1 = T.COL_DN1[ck]; return d1 == -1 || d1 > rt; }
          return T.COL_DN2[ck] == rt;
        }
      }
      return false;
    }
    if (type == R_HORSE) {
      int hcnt = T.H_CNT[from];
      for (int k = 0; k < hcnt; k++) {
        if (T.H_TO[from][k] == to) return board[T.H_LEG[from][k]] == 0;
      }
      return false;
    }
    if (type == R_PAWN) {
      if (side == 1) {
        if (rt == rf - 1 && ct == cf) return true;
        return rf <= 4 && rt == rf && std::abs(ct - cf) == 1;
      } else {
        if (rt == rf + 1 && ct == cf) return true;
        return rf >= 5 && rt == rf && std::abs(ct - cf) == 1;
      }
    }
    if (type == R_KING) {
      int kcnt = T.K_CNT[from];
      for (int k = 0; k < kcnt; k++) if (T.K_TO[from][k] == to) return true;
      return false;
    }
    if (type == R_ADV) {
      int acnt = T.A_CNT[from];
      for (int k = 0; k < acnt; k++) if (T.A_TO[from][k] == to) return true;
      return false;
    }
    // R_ELE
    int ecnt = T.E_CNT[from];
    for (int k = 0; k < ecnt; k++) {
      if (T.E_TO[from][k] == to) return board[T.E_EYE[from][k]] == 0;
    }
    return false;
  }

  int quiescence(int side, int alpha, int beta, int ply, uint64_t hash, int knownInCheck = -1) {
    nodes++;
    checkTime();
    if (aborted) return 0;

    int origAlpha = alpha;
    uint16_t ttBest = 0;
    if (cfg.qSearchTT) {
      TTEntry e;
      if (tt->probe(hash, e)) {
        ttBest = e.move;
        int ttScore = e.score;
        if (ttScore > MATE_SCORE - 100) ttScore -= ply;
        else if (ttScore < -MATE_SCORE + 100) ttScore += ply;
        if (e.flag == 1 || (e.flag == 2 && ttScore >= beta) || (e.flag == 3 && ttScore <= alpha)) {
          return ttScore;
        }
      }
    }

    bool inCheck = cfg.searchFix && (knownInCheck >= 0 ? (knownInCheck != 0) : isInCheckFast(side));
    int standPat = -INF_SCORE;
    if (!inCheck) {
      standPat = evaluate(side);
      if (standPat >= beta) return beta;
      if (standPat > alpha) alpha = standPat;
      if (ply >= MAX_PLY - 1) return standPat;
    } else if (ply >= MAX_PLY - 1) {
      return evaluate(side);
    }

    int offset = ply * MOVE_STRIDE;
    int count = inCheck ? genAllMoves(side, offset) : genCaptures(side, offset);
    if (count == 0) return inCheck ? (-MATE_SCORE + ply) : alpha;
    if (inCheck) scoreMoveList(offset, count, ttBest, ply, -1, side);
    else scoreCaptures(offset, count);

    int bestScore = inCheck ? (-MATE_SCORE + ply) : standPat;
    uint16_t bestMove = 0;
    int legalCount = 0;

    for (int i = 0; i < count; i++) {
      uint16_t m = pickBestMove(offset, i, count);
      int from = m >> 7, to = m & 0x7f, piece = board[from], cap = board[to];
      int capVal = T.BASE_VAL_OFF[cap + 7];
      bool deltaCandidate = !inCheck && (standPat + capVal + 180 < alpha) && (capVal < 9000);
      bool seeBad = !inCheck && cfg.fastSEE && !seeGE(from, to, -50);
      if (!cfg.searchFix && deltaCandidate) continue;

      int prevRK = rKingSq, prevBK = bKingSq;
      board[to] = static_cast<int8_t>(piece); board[from] = 0;
      int rf = T.SQ_ROW[from], cf = T.SQ_COL[from];
      int rt = T.SQ_ROW[to], ct = T.SQ_COL[to];
      uint16_t bitCF = static_cast<uint16_t>(1u << cf), bitRF = static_cast<uint16_t>(1u << rf);
      uint16_t bitCT = static_cast<uint16_t>(1u << ct), bitRT = static_cast<uint16_t>(1u << rt);
      rowMask[rf] ^= bitCF; colMask[cf] ^= bitRF;
      if (cap == 0) { rowMask[rt] |= bitCT; colMask[ct] |= bitRT; }
      if (piece == R_KING) rKingSq = to; else if (piece == -R_KING) bKingSq = to;
      if (cap == R_KING) rKingSq = -1; else if (cap == -R_KING) bKingSq = -1;

      if (isInCheckFast(side)) {
        board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
        rKingSq = prevRK; bKingSq = prevBK;
        rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
        if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
        continue;
      }

      int childCheck = -1;
      if (deltaCandidate || seeBad) {
        childCheck = isInCheckFast(-side) ? 1 : 0;
        if (!childCheck) {
          board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
          rKingSq = prevRK; bKingSq = prevBK;
          rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
          if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
          continue;
        }
      }

      legalCount++;
      int capSlot = makeMoveList(from, to, piece, cap);
      int pOff = T.PIECE_OFF_90[piece + 7];
      int idxF = pOff + from, idxT = pOff + to;
      int dMg = T.MG_PSQT[idxT] - T.MG_PSQT[idxF];
      int dEg = T.EG_PSQT[idxT] - T.EG_PSQT[idxF];
      int dPhase = 0;
      uint64_t nhash = hash ^ T.Z_SIDE ^ T.Z_PIECE[idxF] ^ T.Z_PIECE[idxT];
      if (cap != 0) {
        int idxC = T.PIECE_OFF_90[cap + 7] + to;
        dMg -= T.MG_PSQT[idxC];
        dEg -= T.EG_PSQT[idxC];
        dPhase = -T.PHASE_OFF[cap + 7];
        nhash ^= T.Z_PIECE[idxC];
      }
      incMg += dMg; incEg += dEg; incPhase += dPhase;

      int score = -quiescence(-side, -beta, -alpha, ply + 1, nhash, cfg.v33Opt ? childCheck : -1);

      incMg -= dMg; incEg -= dEg; incPhase -= dPhase;
      unmakeMoveList(from, to, piece, cap, capSlot);
      board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
      rKingSq = prevRK; bKingSq = prevBK;
      rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
      if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }

      if (aborted) return 0;
      if (score > bestScore) {
        bestScore = score;
        bestMove = m;
        if (score > alpha) {
          alpha = score;
          if (alpha >= beta) {
            if (cfg.qSearchTT) {
              int ss = bestScore > MATE_SCORE - 100 ? bestScore + ply : (bestScore < -MATE_SCORE + 100 ? bestScore - ply : bestScore);
              tt->store(hash, ss, bestMove, 0, 2, ttAge);
            }
            return beta;
          }
        }
      }
    }
    if (inCheck && legalCount == 0) return -MATE_SCORE + ply;
    if (cfg.qSearchTT && bestMove) {
      int ss = bestScore > MATE_SCORE - 100 ? bestScore + ply : (bestScore < -MATE_SCORE + 100 ? bestScore - ply : bestScore);
      tt->store(hash, ss, bestMove, 0, bestScore > origAlpha ? 1 : 3, ttAge);
    }
    return alpha;
  }

  int alphaBeta(int side, int depth, int alpha, int beta, int ply, uint64_t hash, int pathLen, bool allowNull, int prevKey, int extLeft, int knownInCheck = -1, int prev2Key = -1) {
    nodes++;
    checkTime();
    if (aborted) return 0;

    if (ply > 0) {
      int repCount = 0;
      for (int i = pathLen - 2; i >= 0; i -= 2) {
        if (pathHash[i] == hash) {
          if (++repCount >= 1) return (side == 1 ? -15 : 15);
        }
      }
    }

    int origAlpha = alpha;
    bool isPV = (beta - alpha) > 1;
    uint16_t ttBest = 0;
    bool ttHit = false;
    TTEntry tte{};

    if (tt->probe(hash, tte)) {
      ttHit = true;
      ttBest = tte.move;
      if (tte.depth >= depth && ply > 0 && !isPV) {
        int ttScore = tte.score;
        if (ttScore > MATE_SCORE - 100) ttScore -= ply;
        else if (ttScore < -MATE_SCORE + 100) ttScore += ply;
        if (tte.flag == 1) return ttScore;
        if (tte.flag == 2 && ttScore >= beta) return ttScore;
        if (tte.flag == 3 && ttScore <= alpha) return ttScore;
      }
    }

    bool inCheck = (cfg.v33Opt && knownInCheck >= 0) ? (knownInCheck != 0) : isInCheckFast(side);
    if (inCheck && extLeft > 0) { depth++; extLeft--; }
    if (depth <= 0 || ply >= MAX_PLY - 1) return quiescence(side, alpha, beta, ply, hash, cfg.v33Opt ? (inCheck ? 1 : 0) : -1);

    // Internal Iterative Reductions (IIR)
    if (!exactMateMode && !ttBest && depth >= 4 && !inCheck) depth--;

    int rawEval = inCheck ? -INF_SCORE : evaluate(side);
    int staticEval = rawEval;
    if (cfg.corrHist && !inCheck) {
      int sIdx = (side == 1 ? 0 : 1);
      int corr = corrHist[sIdx][static_cast<int>(pawnHash & 16383ULL)];
      if (cfg.v34MultiCorr) {
        corr = (corr * 2 + nonPawnCorrHist[sIdx][static_cast<int>(nonPawnHash & 16383ULL)] * 2) / 3;
      }
      staticEval += corr / 32;
    }
    if (cfg.v33Opt && ttHit && !inCheck && std::abs(tte.score) < MATE_SCORE - 500) {
      int ttSc = tte.score;
      if (tte.flag == 1 || (tte.flag == 2 && ttSc > staticEval) || (tte.flag == 3 && ttSc < staticEval)) {
        staticEval = ttSc;
      }
    }
    if (ply < MAX_PLY) evalStack[ply] = static_cast<int16_t>(staticEval);
    bool improving = !inCheck && ply >= 2 && evalStack[ply - 2] > -INF_SCORE + 1000 && staticEval > evalStack[ply - 2];

    const bool nnueTune = (cfg.v35NnueSearch && nnue && nnue->loaded);
    if (!exactMateMode && !isPV && !inCheck && depth <= ((cfg.v34Search || nnueTune) ? 2 : 1) &&
        staticEval + (nnueTune ? 220 : 200) * depth <= alpha) {
      int q = quiescence(side, alpha, beta, ply, hash, cfg.v33Opt ? 0 : -1);
      if (q <= alpha) return q;
    }
    if (!exactMateMode && !isPV && !inCheck && depth <= (cfg.v34Search ? 6 : (nnueTune ? 5 : 3)) && beta < MATE_SCORE - 200) {
      int margin = cfg.v34Search
        ? ((improving ? 80 : 105) * depth)
        : (nnueTune ? ((improving ? 75 : 100) * depth) : ((improving ? 115 : 90) * depth));
      if (staticEval - margin >= beta) return staticEval - margin;
    }
    if (!exactMateMode && allowNull && !isPV && !inCheck && depth >= 3 && staticEval >= beta && incPhase >= 4) {
      int R = cfg.v34Search
        ? (3 + depth / 4 + std::min(3, (staticEval - beta) / 200))
        : (nnueTune
            ? (3 + depth / 4 + std::min(2, (staticEval - beta) / 220))
            : (2 + (depth >= 6 ? 1 : 0) + ((staticEval - beta > 180) ? 1 : 0)));
      int nullScore = -alphaBeta(-side, depth - 1 - R, -beta, -beta + 1, ply + 1, hash ^ T.Z_SIDE, pathLen, false, -1, extLeft, cfg.v33Opt ? 0 : -1, -1);
      if (aborted) return 0;
      if (nullScore >= beta) return beta;
    }

    int offset = ply * MOVE_STRIDE;
    bool ttCap = (ttBest != 0 && board[ttBest & 0x7f] != 0);
    int bestScore = -INF_SCORE, legalCount = 0, quietCount = 0;
    uint16_t bestMove = 0;
    int lmpLimit = improving ? (5 + depth * depth) : (3 + depth * depth);
    pathHash[pathLen] = hash;

    // Stage 0: Hoisted TT-move early-exit (skip genAllMoves + scoreMoveList on ~65% of cut-nodes!)
    uint16_t triedTTMove = 0;
    bool ttCutoff = false;
    if (cfg.v33Opt && ttBest != 0 && isPseudoLegal(side, ttBest)) {
      triedTTMove = ttBest;
      uint16_t m = ttBest;
      int from = m >> 7, to = m & 0x7f, piece = board[from], cap = board[to];
      int prevRK = rKingSq, prevBK = bKingSq;
      board[to] = static_cast<int8_t>(piece); board[from] = 0;
      int rf = T.SQ_ROW[from], cf = T.SQ_COL[from], rt = T.SQ_ROW[to], ct = T.SQ_COL[to];
      uint16_t bitCF = static_cast<uint16_t>(1u << cf), bitRF = static_cast<uint16_t>(1u << rf);
      uint16_t bitCT = static_cast<uint16_t>(1u << ct), bitRT = static_cast<uint16_t>(1u << rt);
      rowMask[rf] ^= bitCF; colMask[cf] ^= bitRF;
      if (cap == 0) { rowMask[rt] |= bitCT; colMask[ct] |= bitRT; }
      if (piece == R_KING) rKingSq = to; else if (piece == -R_KING) bKingSq = to;
      if (cap == R_KING) rKingSq = -1; else if (cap == -R_KING) bKingSq = -1;

      if (!isInCheckFast(side)) {
        legalCount = 1;
        int givesCheck = isInCheckFast(-side) ? 1 : 0;
        int capSlot = makeMoveList(from, to, piece, cap);
        int pOff = T.PIECE_OFF_90[piece + 7];
        int idxF = pOff + from, idxT = pOff + to;
        int dMg = T.MG_PSQT[idxT] - T.MG_PSQT[idxF];
        int dEg = T.EG_PSQT[idxT] - T.EG_PSQT[idxF];
        int dPhase = 0;
        uint64_t nhash = hash ^ T.Z_SIDE ^ T.Z_PIECE[idxF] ^ T.Z_PIECE[idxT];
        uint64_t prevPawnHash = pawnHash, prevNonPawnHash = nonPawnHash;
        if (piece == R_PAWN || piece == -R_PAWN) pawnHash ^= T.Z_PIECE[idxF] ^ T.Z_PIECE[idxT];
        else nonPawnHash ^= T.Z_PIECE[idxF] ^ T.Z_PIECE[idxT];
        if (cap != 0) {
          int idxC = T.PIECE_OFF_90[cap + 7] + to;
          dMg -= T.MG_PSQT[idxC]; dEg -= T.EG_PSQT[idxC]; dPhase = -T.PHASE_OFF[cap + 7];
          nhash ^= T.Z_PIECE[idxC];
          if (cap == R_PAWN || cap == -R_PAWN) pawnHash ^= T.Z_PIECE[idxC];
          else nonPawnHash ^= T.Z_PIECE[idxC];
        }
        incMg += dMg; incEg += dEg; incPhase += dPhase;

        int score = -alphaBeta(-side, depth - 1, -beta, -alpha, ply + 1, nhash, pathLen + 1, true, idxT, extLeft, givesCheck, prevKey);

        incMg -= dMg; incEg -= dEg; incPhase -= dPhase;
        pawnHash = prevPawnHash; nonPawnHash = prevNonPawnHash;
        unmakeMoveList(from, to, piece, cap, capSlot);
        board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
        rKingSq = prevRK; bKingSq = prevBK;
        rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
        if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
        if (aborted) return 0;

        bestScore = score; bestMove = m;
        if (score > alpha) {
          alpha = score;
          if (alpha >= beta) {
            if (cap == 0 && ply < MAX_PLY) {
              if (killer1[ply] != m) { killer2[ply] = killer1[ply]; killer1[ply] = m; }
              if (prevKey >= 0) counterMoves[prevKey] = m;
              int bonus = std::min(2000, depth * depth * 16);
              int chB = prevKey >= 0 ? prevKey * 1350 : -1;
              int fhB = (cfg.v34Search && prev2Key >= 0) ? prev2Key * 1350 : -1;
              updateHist32(historyTable, idxT, bonus);
              if (chB >= 0) updateHist16(contHist.get(), chB + idxT, bonus);
              if (fhB >= 0) updateHist16(follHist.get(), fhB + idxT, bonus);
            }
            ttCutoff = true;
          }
        }
        if (!ttCutoff && cap == 0) quietTried[offset + quietCount++] = static_cast<int16_t>(idxT);
      } else {
        board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
        rKingSq = prevRK; bKingSq = prevBK;
        rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
        if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
      }
    }

    int count = 0;
    if (!ttCutoff) {
      count = genAllMoves(side, offset);
      scoreMoveList(offset, count, ttBest, ply, prevKey, side, prev2Key);
    }

    for (int i = 0; i < count; i++) {
      uint16_t m = pickBestMove(offset, i, count);
      if (m == triedTTMove) continue;
      int from = m >> 7, to = m & 0x7f, piece = board[from], cap = board[to];

      int prevRK = rKingSq, prevBK = bKingSq;
      board[to] = static_cast<int8_t>(piece); board[from] = 0;
      int rf = T.SQ_ROW[from], cf = T.SQ_COL[from], rt = T.SQ_ROW[to], ct = T.SQ_COL[to];
      uint16_t bitCF = static_cast<uint16_t>(1u << cf), bitRF = static_cast<uint16_t>(1u << rf);
      uint16_t bitCT = static_cast<uint16_t>(1u << ct), bitRT = static_cast<uint16_t>(1u << rt);
      rowMask[rf] ^= bitCF; colMask[cf] ^= bitRF;
      if (cap == 0) { rowMask[rt] |= bitCT; colMask[ct] |= bitRT; }
      if (piece == R_KING) rKingSq = to; else if (piece == -R_KING) bKingSq = to;
      if (cap == R_KING) rKingSq = -1; else if (cap == -R_KING) bKingSq = -1;

      if (isInCheckFast(side)) {
        board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
        rKingSq = prevRK; bKingSq = prevBK;
        rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
        if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
        continue;
      }

      bool givesCheck = isInCheckFast(-side);
      if (!exactMateMode && !isPV && !inCheck && legalCount > 0 && cap == 0 && !givesCheck) {
        int qIdxT = T.PIECE_OFF_90[piece + 7] + to;
        int qHist = historyTable[qIdxT] + (prevKey >= 0 ? contHist[prevKey * 1350 + qIdxT] : 0) + ((cfg.v34Search && prev2Key >= 0) ? follHist[prev2Key * 1350 + qIdxT] : 0);
        if ((depth <= 3 && staticEval + (depth == 1 ? 150 : (depth == 2 ? 290 : 450)) <= alpha) ||
            (depth <= 3 && quietCount >= lmpLimit) ||
            (cfg.v34Search && depth <= 3 && legalCount >= 2 && qHist < -2200 * depth)) {
          board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
          rKingSq = prevRK; bKingSq = prevBK;
          rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
          if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
          continue;
        }
      }
      legalCount++;

      int capSlot = makeMoveList(from, to, piece, cap);
      int pOff = T.PIECE_OFF_90[piece + 7];
      int idxF = pOff + from, idxT = pOff + to;
      int dMg = T.MG_PSQT[idxT] - T.MG_PSQT[idxF];
      int dEg = T.EG_PSQT[idxT] - T.EG_PSQT[idxF];
      int dPhase = 0;
      uint64_t nhash = hash ^ T.Z_SIDE ^ T.Z_PIECE[idxF] ^ T.Z_PIECE[idxT];
      uint64_t prevPawnHash = pawnHash, prevNonPawnHash = nonPawnHash;
      if (piece == R_PAWN || piece == -R_PAWN) pawnHash ^= T.Z_PIECE[idxF] ^ T.Z_PIECE[idxT];
      else nonPawnHash ^= T.Z_PIECE[idxF] ^ T.Z_PIECE[idxT];
      if (cap != 0) {
        int idxC = T.PIECE_OFF_90[cap + 7] + to;
        dMg -= T.MG_PSQT[idxC]; dEg -= T.EG_PSQT[idxC]; dPhase = -T.PHASE_OFF[cap + 7];
        nhash ^= T.Z_PIECE[idxC];
        if (cap == R_PAWN || cap == -R_PAWN) pawnHash ^= T.Z_PIECE[idxC];
        else nonPawnHash ^= T.Z_PIECE[idxC];
      }

      incMg += dMg; incEg += dEg; incPhase += dPhase;

      int score;
      if (legalCount == 1) {
        score = -alphaBeta(-side, depth - 1, -beta, -alpha, ply + 1, nhash, pathLen + 1, true, idxT, extLeft, cfg.v33Opt ? (givesCheck ? 1 : 0) : -1, prevKey);
      } else {
        int reduction = 0;
        if (!exactMateMode && depth >= 3 && legalCount >= 3 && cap == 0 && !inCheck) {
          int dIdx = depth < 32 ? depth : 31, mIdx = legalCount < 64 ? legalCount : 63;
          reduction = T.LMR_TABLE[dIdx * 64 + mIdx];
          if (isPV && reduction > 0) reduction--;
          if (givesCheck && reduction > 0) reduction--;
          if (ply < MAX_PLY && (m == killer1[ply] || m == killer2[ply] || (prevKey >= 0 && m == counterMoves[prevKey])) && reduction > 0) reduction--;
          if (cfg.lmrImproving) {
            if (!improving) reduction++;
            if (ttCap) reduction++;
          }
          int hs = historyTable[idxT] + (prevKey >= 0 ? contHist[prevKey * 1350 + idxT] : 0) + ((cfg.v34Search && prev2Key >= 0) ? follHist[prev2Key * 1350 + idxT] : 0);
          int hAdj = hs / 3500;
          if (hAdj > 2) hAdj = 2; else if (hAdj < -2) hAdj = -2;
          reduction -= hAdj;
          if (reduction >= depth - 1) reduction = depth - 2;
          if (reduction < 0) reduction = 0;
        }
        score = -alphaBeta(-side, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, nhash, pathLen + 1, true, idxT, extLeft, cfg.v33Opt ? (givesCheck ? 1 : 0) : -1, prevKey);
        if (!aborted && score > alpha && reduction > 0) {
          score = -alphaBeta(-side, depth - 1, -alpha - 1, -alpha, ply + 1, nhash, pathLen + 1, true, idxT, extLeft, cfg.v33Opt ? (givesCheck ? 1 : 0) : -1, prevKey);
        }
        if (!aborted && score > alpha && score < beta) {
          score = -alphaBeta(-side, depth - 1, -beta, -alpha, ply + 1, nhash, pathLen + 1, true, idxT, extLeft, cfg.v33Opt ? (givesCheck ? 1 : 0) : -1, prevKey);
        }
      }

      incMg -= dMg; incEg -= dEg; incPhase -= dPhase;
      pawnHash = prevPawnHash; nonPawnHash = prevNonPawnHash;
      unmakeMoveList(from, to, piece, cap, capSlot);
      board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
      rKingSq = prevRK; bKingSq = prevBK;
      rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
      if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
      if (aborted) return 0;

      if (score > bestScore) {
        bestScore = score; bestMove = m;
        if (score > alpha) {
          alpha = score;
          if (alpha >= beta) {
            if (cap == 0 && ply < MAX_PLY) {
              if (killer1[ply] != m) { killer2[ply] = killer1[ply]; killer1[ply] = m; }
              if (prevKey >= 0) counterMoves[prevKey] = m;
              int bonus = std::min(2000, depth * depth * 16);
              int chB = prevKey >= 0 ? prevKey * 1350 : -1;
              int fhB = (cfg.v34Search && prev2Key >= 0) ? prev2Key * 1350 : -1;
              updateHist32(historyTable, idxT, bonus);
              if (chB >= 0) updateHist16(contHist.get(), chB + idxT, bonus);
              if (fhB >= 0) updateHist16(follHist.get(), fhB + idxT, bonus);
              for (int q = 0; q < quietCount; q++) {
                int qk = quietTried[offset + q];
                updateHist32(historyTable, qk, -bonus);
                if (chB >= 0) updateHist16(contHist.get(), chB + qk, -bonus);
                if (fhB >= 0) updateHist16(follHist.get(), fhB + qk, -bonus);
              }
            }
            break;
          }
        }
      }
      if (cap == 0 && quietCount < MOVE_STRIDE) quietTried[offset + quietCount++] = static_cast<int16_t>(idxT);
    }

    if (legalCount == 0) return -MATE_SCORE + ply;

    uint8_t flag = (bestScore <= origAlpha) ? 3 : ((bestScore >= beta) ? 2 : 1);
    if (cfg.corrHist && !inCheck && (bestMove == 0 || board[bestMove & 0x7f] == 0) &&
        std::abs(bestScore) < MATE_SCORE - 500) {
      if (flag == 1 || (flag == 2 && bestScore > staticEval) || (flag == 3 && bestScore < staticEval)) {
        int err = std::clamp(bestScore - staticEval, -256, 256);
        int weight = std::min(depth * depth + 2 * depth + 1, 128);
        int sIdx = (side == 1 ? 0 : 1);
        int scaled = err * 32;
        int16_t& entry = corrHist[sIdx][static_cast<int>(pawnHash & 16383ULL)];
        int next = (entry * (256 - weight) + scaled * weight) / 256;
        entry = static_cast<int16_t>(std::clamp(next, -8192, 8192));
        if (cfg.v34MultiCorr) {
          int16_t& npEntry = nonPawnCorrHist[sIdx][static_cast<int>(nonPawnHash & 16383ULL)];
          int npNext = (npEntry * (256 - weight) + scaled * weight) / 256;
          npEntry = static_cast<int16_t>(std::clamp(npNext, -8192, 8192));
        }
      }
    }

    int storeScore = bestScore;
    if (storeScore > MATE_SCORE - 100) storeScore += ply;
    else if (storeScore < -MATE_SCORE + 100) storeScore -= ply;
    tt->store(hash, storeScore, bestMove, depth, flag, ttAge);
    return bestScore;
  }

  SearchResult search(const int8_t* startBoard, int side, int timeMs, int maxDepth,
                      const std::vector<uint64_t>& repHistory, bool exactMate = false, bool verbose = false) {
    auto t0 = std::chrono::steady_clock::now();
    nodes = 0; aborted = false; exactMateMode = exactMate;
    deadline = t0 + std::chrono::milliseconds(timeMs);
    ttAge = static_cast<uint8_t>((ttAge + 1) & 0xff);
    if (ttAge == 0) ttAge = 1;
    std::memset(killer1, 0, sizeof(killer1));
    std::memset(killer2, 0, sizeof(killer2));
    for (int i = 0; i < 1350; i++) historyTable[i] >>= 1;

    int seedLen = static_cast<int>(std::min<size_t>(repHistory.size(), 180));
    for (int i = 0; i < seedLen; i++) pathHash[i] = repHistory[i];

    initState(startBoard);
    uint64_t rootHash = computeHash(board, side);

    uint16_t bestMove = 0;
    int bestScore = 0, completedDepth = 0, prevScore = 0;

    for (int d = 1; d <= maxDepth; d++) {
      int delta = cfg.v34Search ? 25 : 45;
      int alpha = (!exactMate && d >= 4 && std::abs(prevScore) < MATE_SCORE - 500) ? prevScore - delta : -INF_SCORE;
      int beta  = (!exactMate && d >= 4 && std::abs(prevScore) < MATE_SCORE - 500) ? prevScore + delta :  INF_SCORE;
      int score = 0;

      while (true) {
        score = alphaBeta(side, d, alpha, beta, 0, rootHash, seedLen, true, -1, 3);
        if (aborted) break;
        if (score <= alpha) {
          delta *= 2; alpha = delta > 400 ? -INF_SCORE : std::max(-INF_SCORE, prevScore - delta);
        } else if (score >= beta) {
          delta *= 2; beta = delta > 400 ? INF_SCORE : std::min(INF_SCORE, prevScore + delta);
        } else break;
      }
      if (aborted) break;

      completedDepth = d; bestScore = score; prevScore = score;
      TTEntry e;
      if (tt->probe(rootHash, e) && e.move) bestMove = e.move;

      if (verbose) {
        auto ms = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count());
        std::cout << "info depth " << d << " score cp " << bestScore
                  << " nodes " << nodes << " time " << ms
                  << " nps " << (nodes * 1000 / ms)
                  << " pv " << moveToUci(bestMove) << std::endl;
      }
      if (std::abs(score) > MATE_SCORE - 100) break;
      auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
      if (elapsed > timeMs * 0.65) break;
    }

    if (cfg.searchFix && bestMove == 0) {
      initState(startBoard);
      int cnt = genAllMoves(side, 0);
      for (int i = 0; i < cnt; i++) {
        uint16_t m = moveStack[i];
        int from = m >> 7, to = m & 0x7f, piece = board[from], cap = board[to];
        int prevRK = rKingSq, prevBK = bKingSq;
        board[to] = static_cast<int8_t>(piece); board[from] = 0;
        int rf = T.SQ_ROW[from], cf = T.SQ_COL[from], rt = T.SQ_ROW[to], ct = T.SQ_COL[to];
        uint16_t bitCF = static_cast<uint16_t>(1u << cf), bitRF = static_cast<uint16_t>(1u << rf);
        uint16_t bitCT = static_cast<uint16_t>(1u << ct), bitRT = static_cast<uint16_t>(1u << rt);
        rowMask[rf] ^= bitCF; colMask[cf] ^= bitRF;
        if (cap == 0) { rowMask[rt] |= bitCT; colMask[ct] |= bitRT; }
        if (piece == R_KING) rKingSq = to; else if (piece == -R_KING) bKingSq = to;
        if (cap == R_KING) rKingSq = -1; else if (cap == -R_KING) bKingSq = -1;
        bool ok = !isInCheckFast(side);
        board[from] = static_cast<int8_t>(piece); board[to] = static_cast<int8_t>(cap);
        rKingSq = prevRK; bKingSq = prevBK;
        rowMask[rf] |= bitCF; colMask[cf] |= bitRF;
        if (cap == 0) { rowMask[rt] ^= bitCT; colMask[ct] ^= bitRT; }
        if (ok) { bestMove = m; break; }
      }
    }
    int elapsedMs = static_cast<int>(std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count()));
    return {bestMove, bestScore, completedDepth, nodes, elapsedMs};
  }
};

// ============================================================================
// Multi-threaded Lazy SMP Engine Wrapper
// ============================================================================
class Engine {
public:
  EngineConfig cfg;
  TranspositionTable tt;
  int threads = 1;
  std::unique_ptr<Worker> mainWorker;
  std::shared_ptr<NNUEWeights> nnue;

  explicit Engine(EngineConfig c = EngineConfig{}, int numThreads = 1, std::shared_ptr<NNUEWeights> n = nullptr)
      : cfg(c), tt(c.hashMB, c.twoWayTT), threads(std::max(1, numThreads)),
        mainWorker(std::make_unique<Worker>(&tt, c)), nnue(std::move(n)) {
    mainWorker->nnue = nnue ? nnue.get() : nullptr;
  }

  bool loadNNUE(const std::string& path) {
    auto w = std::make_shared<NNUEWeights>();
    if (!w->load(path)) return false;
    nnue = std::move(w);
    mainWorker->nnue = nnue.get();
    return true;
  }

  void clearTT() {
    tt.clear();
    mainWorker->clearHeuristics();
  }

  void setHash(size_t mb) {
    cfg.hashMB = mb;
    tt.resize(mb, cfg.twoWayTT);
  }

  SearchResult search(const std::array<int8_t, 90>& b, int side, int timeMs, int maxDepth,
                      const std::vector<uint64_t>& repHistory = {}, bool exactMate = false, bool verbose = false) {
    if (threads <= 1) {
      mainWorker->stopFlag = nullptr;
      return mainWorker->search(b.data(), side, timeMs, maxDepth, repHistory, exactMate, verbose);
    }
    std::atomic<bool> stop{false};
    mainWorker->stopFlag = &stop;
    std::vector<std::thread> helpers;
    std::vector<std::unique_ptr<Worker>> helperWorkers;
    for (int t = 1; t < threads; t++) {
      helperWorkers.push_back(std::make_unique<Worker>(&tt, cfg));
      helperWorkers.back()->stopFlag = &stop;
      helperWorkers.back()->nnue = nnue ? nnue.get() : nullptr;
      Worker* hw = helperWorkers.back().get();
      helpers.emplace_back([&, hw, t]() {
        // Slight depth offset for Lazy SMP diversity
        hw->search(b.data(), side, timeMs, std::max(1, maxDepth - (t & 1)), repHistory, exactMate, false);
      });
    }
    SearchResult res = mainWorker->search(b.data(), side, timeMs, maxDepth, repHistory, exactMate, verbose);
    stop.store(true, std::memory_order_relaxed);
    for (auto& th : helpers) th.join();
    for (auto& hw : helperWorkers) res.nodes += hw->nodes;
    return res;
  }
};

// ============================================================================
// Built-in Reliable Evaluation Baseline & Pentanomial SPRT Arena Harness
// ============================================================================
const std::vector<std::vector<std::string>> BASELINE_OPENINGS = {
  // 1. Central Cannon vs Screen Horses (中炮对屏风马, 16 lines)
  {"h2e2", "h9g7", "h0g2", "i9h9"},
  {"h2e2", "h9g7", "h0g2", "g6g5"},
  {"h2e2", "h9g7", "h0g2", "c6c5"},
  {"h2e2", "h9g7", "g3g4", "b9c7"},
  {"h2e2", "h9g7", "c3c4", "b9c7"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "i0h0", "i9h9"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "i0i1", "i9h9"},
  {"h2e2", "h9g7", "b0c2", "b9c7", "c3c4", "c6c5"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "b2c2", "g6g5"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "b2d2", "g6g5"},
  {"h2e2", "h9g7", "b0c2", "b9c7", "b2b4", "g6g5"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "e3e4", "i9h9"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "c3c4", "c6c5"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "i0h0", "h7i7"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "b0c2", "g6g5"},
  {"b2e2", "b9c7", "b0c2", "h9g7", "a0b0", "a9b9"},
  // 2. Central Cannon vs Same/Opposite Direction Cannons (顺炮/列炮, 10 lines)
  {"h2e2", "h7e7", "h0g2", "h9g7", "i0h0", "i9i8"},
  {"h2e2", "h7e7", "h0g2", "h9g7", "i0i1", "i9h9"},
  {"h2e2", "h7e7", "h0g2", "h9g7", "b0c2", "i9h9"},
  {"h2e2", "h7e7", "h0g2", "b9c7", "i0h0", "h9g7"},
  {"h2e2", "h7e7", "b0c2", "h9g7", "a0b0", "b9c7"},
  {"h2e2", "b7e7", "h0g2", "b9c7", "i0h0", "h9g7"},
  {"h2e2", "b7e7", "h0g2", "h9g7", "i0i1", "b9c7"},
  {"h2e2", "b7e7", "b0c2", "b9c7", "c3c4", "a9b9"},
  {"b2e2", "b7e7", "b0c2", "b9c7", "a0b0", "a9a8"},
  {"b2e2", "h7e7", "b0c2", "h9g7", "a0b0", "b9c7"},
  // 3. Central Cannon vs Sandwich/Single Horse (反宫马/单提马, 8 lines)
  {"h2e2", "b9c7", "h0g2", "h7f7", "i0h0", "h9g7"},
  {"h2e2", "b9c7", "h0g2", "h7f7", "c3c4", "h9g7"},
  {"h2e2", "b9c7", "h0g2", "h7f7", "g3g4", "g6g5"},
  {"h2e2", "b9c7", "h0g2", "h7f7", "b0c2", "h9g7"},
  {"h2e2", "b9c7", "h0g2", "h9i7", "i0h0", "h7f7"},
  {"h2e2", "b9c7", "h0g2", "h9i7", "c3c4", "h7f7"},
  {"h2e2", "h9g7", "h0g2", "b9a7", "c3c4", "i9h9"},
  {"h2e2", "h9g7", "h0g2", "b9c7", "c3c4", "g9e7"},
  // 4. Pawn Opening (仙人指路, 10 lines)
  {"c3c4", "b7c7", "b2e2", "h9g7"},
  {"c3c4", "b7c7", "h0g2", "h9g7"},
  {"c3c4", "b7c7", "c0e2", "h9g7"},
  {"c3c4", "c6c5", "b2e2", "h9g7"},
  {"c3c4", "g6g5", "b2e2", "h9g7"},
  {"c3c4", "c9e7", "h2e2", "b9c7"},
  {"c3c4", "b9c7", "b2e2", "h9g7"},
  {"c3c4", "h7e7", "h0g2", "h9g7"},
  {"g3g4", "h7g7", "h2e2", "b9c7"},
  {"g3g4", "g6g5", "h2e2", "b9c7"},
  // 5. Elephant Opening (飞相局, 8 lines)
  {"c0e2", "h7e7", "b0c2", "h9g7"},
  {"c0e2", "b7e7", "h0g2", "b9c7"},
  {"c0e2", "b7d7", "h0g2", "h9g7"},
  {"c0e2", "h7f7", "h0g2", "h9g7"},
  {"c0e2", "c6c5", "h0g2", "b9c7"},
  {"c0e2", "g6g5", "b0c2", "h9g7"},
  {"c0e2", "b9c7", "b0c2", "h9g7"},
  {"g0e2", "h7e7", "h0g2", "h9g7"},
  // 6. Horse / Cross-Palace / Advisor-Corner Cannon (起马/过宫炮/士角炮, 8 lines)
  {"b0c2", "g6g5", "h2e2", "h9g7"},
  {"b0c2", "c6c5", "c3c4", "b9c7"},
  {"b0c2", "h9g7", "c3c4", "c6c5"},
  {"b0c2", "h7e7", "h0g2", "h9g7"},
  {"h0g2", "c6c5", "g3g4", "b9c7"},
  {"h2d2", "h9g7", "h0g2", "b9c7"},
  {"h2d2", "b7e7", "h0g2", "b9c7"},
  {"b2d2", "b9c7", "b0c2", "h9g7"}
};

bool isMoveLegal(Worker& w, int side, uint16_t targetMove) {
  int cnt = w.genAllMoves(side, 0);
  for (int i = 0; i < cnt; i++) {
    uint16_t m = w.moveStack[i];
    if (m != targetMove) continue;
    int from = m >> 7, to = m & 0x7f, piece = w.board[from], cap = w.board[to];
    int prevRK = w.rKingSq, prevBK = w.bKingSq;
    w.board[to] = static_cast<int8_t>(piece); w.board[from] = 0;
    int rf = T.SQ_ROW[from], cf = T.SQ_COL[from], rt = T.SQ_ROW[to], ct = T.SQ_COL[to];
    uint16_t bitCF = static_cast<uint16_t>(1u << cf), bitRF = static_cast<uint16_t>(1u << rf);
    uint16_t bitCT = static_cast<uint16_t>(1u << ct), bitRT = static_cast<uint16_t>(1u << rt);
    w.rowMask[rf] ^= bitCF; w.colMask[cf] ^= bitRF;
    if (cap == 0) { w.rowMask[rt] |= bitCT; w.colMask[ct] |= bitRT; }
    if (piece == R_KING) w.rKingSq = to; else if (piece == -R_KING) w.bKingSq = to;
    if (cap == R_KING) w.rKingSq = -1; else if (cap == -R_KING) w.bKingSq = -1;
    bool ok = !w.isInCheckFast(side);
    w.board[from] = static_cast<int8_t>(piece); w.board[to] = static_cast<int8_t>(cap);
    w.rKingSq = prevRK; w.bKingSq = prevBK;
    w.rowMask[rf] |= bitCF; w.colMask[cf] |= bitRF;
    if (cap == 0) { w.rowMask[rt] ^= bitCT; w.colMask[ct] ^= bitRT; }
    return ok;
  }
  return false;
}

bool hasAnyLegalMove(Worker& w, int side) {
  int cnt = w.genAllMoves(side, 0);
  for (int i = 0; i < cnt; i++) {
    uint16_t m = w.moveStack[i];
    int from = m >> 7, to = m & 0x7f, piece = w.board[from], cap = w.board[to];
    int prevRK = w.rKingSq, prevBK = w.bKingSq;
    w.board[to] = static_cast<int8_t>(piece); w.board[from] = 0;
    int rf = T.SQ_ROW[from], cf = T.SQ_COL[from], rt = T.SQ_ROW[to], ct = T.SQ_COL[to];
    uint16_t bitCF = static_cast<uint16_t>(1u << cf), bitRF = static_cast<uint16_t>(1u << rf);
    uint16_t bitCT = static_cast<uint16_t>(1u << ct), bitRT = static_cast<uint16_t>(1u << rt);
    w.rowMask[rf] ^= bitCF; w.colMask[cf] ^= bitRF;
    if (cap == 0) { w.rowMask[rt] |= bitCT; w.colMask[ct] |= bitRT; }
    if (piece == R_KING) w.rKingSq = to; else if (piece == -R_KING) w.bKingSq = to;
    if (cap == R_KING) w.rKingSq = -1; else if (cap == -R_KING) w.bKingSq = -1;
    bool ok = !w.isInCheckFast(side);
    w.board[from] = static_cast<int8_t>(piece); w.board[to] = static_cast<int8_t>(cap);
    w.rKingSq = prevRK; w.bKingSq = prevBK;
    w.rowMask[rf] |= bitCF; w.colMask[cf] |= bitRF;
    if (cap == 0) { w.rowMask[rt] ^= bitCT; w.colMask[ct] ^= bitRT; }
    if (ok) return true;
  }
  return false;
}

void validateOpenings(EngineConfig cfg) {
  Engine eng(cfg, 1);
  Worker ref(&eng.tt, eng.cfg);
  std::vector<uint64_t> seen;
  int minSc = 99999, maxSc = -99999, sumSc = 0, bad = 0;
  for (size_t i = 0; i < BASELINE_OPENINGS.size(); i++) {
    int side = 1;
    auto b = parseFen(START_FEN, side);
    bool ok = true;
    for (const auto& uci : BASELINE_OPENINGS[i]) {
      ref.initState(b.data());
      uint16_t m = uciToMove(uci);
      if (!m || !isMoveLegal(ref, side, m)) {
        std::cout << "[ILLEGAL] Opening #" << i << " move=" << uci << std::endl;
        ok = false; bad++; break;
      }
      b[m & 0x7f] = b[m >> 7]; b[m >> 7] = 0;
      side = -side;
    }
    if (!ok) continue;
    uint64_t h = ref.computeHash(b.data(), side);
    for (size_t j = 0; j < seen.size(); j++) {
      if (seen[j] == h) {
        std::cout << "[DUPLICATE] Opening #" << i << " duplicates #" << j << std::endl;
        bad++;
      }
    }
    seen.push_back(h);
    eng.clearTT();
    auto r = eng.search(b, side, 200, 6);
    int redScore = (side == 1) ? r.score : -r.score;
    minSc = std::min(minSc, redScore);
    maxSc = std::max(maxSc, redScore);
    sumSc += redScore;
    if (std::abs(redScore) > 180) std::cout << "[IMBALANCED] Opening #" << i << " score=" << redScore << std::endl;
  }
  std::cout << "[ValidateOpenings] total=" << BASELINE_OPENINGS.size()
            << " errors=" << bad
            << " | Red d6 score: min=" << minSc
            << " max=" << maxSc
            << " avg=" << std::fixed << std::setprecision(1) << (double(sumSc) / BASELINE_OPENINGS.size())
            << std::endl;
}

struct GameStats {
  int result = 0; // +1 red wins, -1 blk wins, 0 draw
  double rDepth = 0, bDepth = 0;
  uint64_t rNodes = 0, bNodes = 0;
  int plies = 0;
  int reason = 0; // 0=mate, 1=adjWin, 2=rep, 3=adjDraw, 4=noCap/maxPly
  std::vector<std::string> moves;
};

GameStats playArenaGame(Engine& engRed, Engine& engBlk, const std::vector<std::string>& opening, int timeMs, bool adjudicate = true) {
  engRed.clearTT(); engBlk.clearTT();
  int side = 1;
  auto b = parseFen(START_FEN, side);
  std::vector<uint64_t> hist;
  Worker ref(&engRed.tt, engRed.cfg);

  std::vector<std::string> playedMoves;
  playedMoves.reserve(240);
  for (const auto& uci : opening) {
    uint16_t m = uciToMove(uci);
    int from = m >> 7, to = m & 0x7f;
    b[to] = b[from]; b[from] = 0;
    side = -side;
    hist.push_back(ref.computeHash(b.data(), side));
    playedMoves.push_back(uci);
  }

  double rD = 0, bD = 0;
  int rMoves = 0, bMoves = 0;
  uint64_t rN = 0, bN = 0;
  int noCap = 0;
  int winStreakRed = 0, winStreakBlk = 0, drawStreak = 0;

  for (int ply = 0; ply < 220; ply++) {
    ref.initState(b.data());
    if (!hasAnyLegalMove(ref, side)) {
      return { -side, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, ply, 0 , playedMoves };
    }
    SearchResult res = (side == 1)
      ? engRed.search(b, side, timeMs, 24, hist)
      : engBlk.search(b, side, timeMs, 24, hist);
    if (!res.bestMove) {
      return { -side, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, ply, 0 , playedMoves };
    }
    if (side == 1) { rD += res.depth; rMoves++; rN += res.nodes; }
    else { bD += res.depth; bMoves++; bN += res.nodes; }

    int redScore = (side == 1) ? res.score : -res.score;
    if (adjudicate && ply >= 20) {
      if (redScore >= 800) { winStreakRed++; winStreakBlk = 0; }
      else if (redScore <= -800) { winStreakBlk++; winStreakRed = 0; }
      else { winStreakRed = 0; winStreakBlk = 0; }
      if (winStreakRed >= 6) return { 1, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, ply + 1, 1 , playedMoves };
      if (winStreakBlk >= 6) return { -1, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, ply + 1, 1 , playedMoves };
    }

    int from = res.bestMove >> 7, to = res.bestMove & 0x7f;
    bool isCap = (b[to] != 0);
    b[to] = b[from]; b[from] = 0;
    playedMoves.push_back(moveToUci(res.bestMove));
    noCap = isCap ? 0 : (noCap + 1);
    side = -side;

    if (adjudicate && ply >= 60 && noCap >= 20 && std::abs(redScore) <= 15) {
      drawStreak++;
      if (drawStreak >= 16) return { 0, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, ply + 1, 3 , playedMoves };
    } else {
      drawStreak = 0;
    }

    uint64_t h = ref.computeHash(b.data(), side);
    int reps = 0;
    for (uint64_t ph : hist) if (ph == h) reps++;
    hist.push_back(h);
    if (reps >= 2) {
      return { 0, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, ply + 1, 2 , playedMoves };
    }
    if (noCap >= 100) {
      return { 0, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, ply + 1, 4 , playedMoves };
    }
  }
  return { 0, rMoves ? rD / rMoves : 0, bMoves ? bD / bMoves : 0, rN, bN, 220, 4 , playedMoves };
}

double normalCdf(double x) {
  return 0.5 * std::erfc(-x / std::sqrt(2.0));
}

void runBaselineMatch(const std::string& nameA, EngineConfig cfgA,
                      const std::string& nameB, EngineConfig cfgB,
                      int numOpenings, int timeMs, int workers = 2, const std::string& logPath = "",
                      std::shared_ptr<NNUEWeights> nnueA = nullptr,
                      std::shared_ptr<NNUEWeights> nnueB = nullptr) {
  int nPairs = std::min<int>(numOpenings, static_cast<int>(BASELINE_OPENINGS.size()));
  workers = std::max(1, std::min(workers, nPairs));

  auto tStart = std::chrono::steady_clock::now();
  std::atomic<int> nextPair{0};
  std::mutex mtx;

  int w = 0, d = 0, l = 0, rW = 0, bW = 0;
  int penta[5] = {0, 0, 0, 0, 0}; // 0:LL, 1:LD, 2:WL+DD, 3:WD, 4:WW
  int reasons[5] = {0, 0, 0, 0, 0};
  double aD = 0, bD = 0;
  uint64_t aN = 0, bN = 0, totPlies = 0;
  int donePairs = 0;
  std::unordered_set<int> completedPairs;

  // Resume from existing JSONL checkpoint if provided
  if (!logPath.empty()) {
    std::ifstream fin(logPath);
    std::string line;
    while (std::getline(fin, line)) {
      if (line.find("\"pair\":") == std::string::npos) continue;
      auto getInt = [&](const std::string& key) -> int {
        auto p = line.find("\"" + key + "\":");
        if (p == std::string::npos) return 0;
        return std::stoi(line.substr(p + key.size() + 3));
      };
      int pid = getInt("pair");
      if (pid < 0 || pid >= nPairs || completedPairs.count(pid)) continue;
      int r1 = getInt("g1"), r2 = getInt("g2");
      int s1 = (r1 == 1) ? 2 : (r1 == 0 ? 1 : 0);
      int s2 = (r2 == -1) ? 2 : (r2 == 0 ? 1 : 0);
      if (r1 == 1) { w++; rW++; } else if (r1 == -1) l++; else d++;
      if (r2 == -1) { w++; bW++; } else if (r2 == 1) l++; else d++;
      penta[s1 + s2]++;
      completedPairs.insert(pid);
      donePairs++;
    }
    if (donePairs > 0) {
      std::cout << "  [Resume] Loaded " << donePairs << "/" << nPairs << " completed pairs from " << logPath << std::endl;
    }
  }
  std::ofstream fout;
  if (!logPath.empty()) fout.open(logPath, std::ios::app);

  auto workerFn = [&]() {
    Engine engA(cfgA, 1, nnueA), engB(cfgB, 1, nnueB);
    while (true) {
      int idx = nextPair.fetch_add(1);
      if (idx >= nPairs) break;
      if (completedPairs.count(idx)) continue;
      const auto& op = BASELINE_OPENINGS[idx];
      auto g1 = playArenaGame(engA, engB, op, timeMs, true);
      auto g2 = playArenaGame(engB, engA, op, timeMs, true);

      // Pair score for A in half-points: 0..4
      int s1 = (g1.result == 1) ? 2 : (g1.result == 0 ? 1 : 0);
      int s2 = (g2.result == -1) ? 2 : (g2.result == 0 ? 1 : 0);
      int pairBin = s1 + s2;

      std::lock_guard<std::mutex> lk(mtx);
      if (g1.result == 1) { w++; rW++; } else if (g1.result == -1) l++; else d++;
      if (g2.result == -1) { w++; bW++; } else if (g2.result == 1) l++; else d++;
      penta[pairBin]++;
      reasons[g1.reason]++; reasons[g2.reason]++;
      aD += g1.rDepth + g2.bDepth;
      bD += g1.bDepth + g2.rDepth;
      aN += g1.rNodes + g2.bNodes;
      bN += g1.bNodes + g2.rNodes;
      totPlies += g1.plies + g2.plies;
      donePairs++;
      if (fout.is_open()) {
        auto writeMoves = [&](const std::vector<std::string>& mv) {
          fout << "[";
          for (size_t k = 0; k < mv.size(); k++) {
            if (k) fout << ",";
            fout << "\"" << mv[k] << "\"";
          }
          fout << "]";
        };
        fout << "{\"pair\":" << idx << ",\"g1\":" << g1.result << ",\"r1\":" << g1.reason
             << ",\"g2\":" << g2.result << ",\"r2\":" << g2.reason << ",\"m1\":";
        writeMoves(g1.moves);
        fout << ",\"m2\":";
        writeMoves(g2.moves);
        fout << "}\n" << std::flush;
      }
      if (donePairs % 10 == 0 || donePairs == nPairs) {
        int totG = donePairs * 2;
        double sc = (w + 0.5 * d) / totG;
        auto sec = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - tStart).count();
        std::cout << "  [Progress " << donePairs << "/" << nPairs << " pairs (" << totG << "g), " << sec << "s] "
                  << w << "W-" << d << "D-" << l << "L (" << std::fixed << std::setprecision(1) << (sc * 100.0) << "%) "
                  << "Penta=[" << penta[0] << "," << penta[1] << "," << penta[2] << "," << penta[3] << "," << penta[4] << "]"
                  << std::endl;
      }
    }
  };

  std::vector<std::thread> threads;
  for (int t = 0; t < workers; t++) threads.emplace_back(workerFn);
  for (auto& th : threads) th.join();

  int total = nPairs * 2;
  double meanPair = (0.0 * penta[0] + 0.25 * penta[1] + 0.5 * penta[2] + 0.75 * penta[3] + 1.0 * penta[4]) / nPairs;
  double varPair = 0.0;
  const double vals[5] = {0.0, 0.25, 0.5, 0.75, 1.0};
  for (int i = 0; i < 5; i++) {
    double diff = vals[i] - meanPair;
    varPair += (static_cast<double>(penta[i]) / nPairs) * diff * diff;
  }
  double stdErr = std::sqrt(std::max(1e-9, varPair / nPairs));
  double zScore = (meanPair - 0.5) / stdErr;
  double los = normalCdf(zScore) * 100.0;

  auto scoreToElo = [](double s) -> double {
    s = std::clamp(s, 0.001, 0.999);
    return -400.0 * std::log10(1.0 / s - 1.0);
  };
  double elo = scoreToElo(meanPair);
  double eloLo = scoreToElo(meanPair - 1.96 * stdErr);
  double eloHi = scoreToElo(meanPair + 1.96 * stdErr);
  double eloErr = 0.5 * (eloHi - eloLo);

  // Pentanomial Gaussian-approximated SPRT LLR for H0=0 Elo vs H1=+15 Elo
  double s0 = 0.5;
  double s1 = 1.0 / (1.0 + std::pow(10.0, -15.0 / 400.0));
  double llr15 = (nPairs / (2.0 * std::max(1e-9, varPair))) * ((meanPair - s0) * (meanPair - s0) - (meanPair - s1) * (meanPair - s1));

  auto totalSec = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - tStart).count();
  std::cout << "BASELINE [" << nameA << " vs " << nameB << "] (" << total << "g = " << nPairs
            << " openings x2 @ " << timeMs << "ms, " << workers << "W, " << totalSec << "s)\n"
            << "  Score : " << w << "W (R:" << rW << ",B:" << bW << ") - " << d << "D - " << l << "L | "
            << std::fixed << std::setprecision(2) << (meanPair * 100.0) << "%\n"
            << "  Penta : [LL:" << penta[0] << ", LD:" << penta[1] << ", WL/DD:" << penta[2]
            << ", WD:" << penta[3] << ", WW:" << penta[4] << "]\n"
            << "  Elo   : " << std::setprecision(1) << (elo >= 0 ? "+" : "") << elo
            << " +/- " << eloErr << " (95% CI: [" << (eloLo >= 0 ? "+" : "") << eloLo
            << ", " << (eloHi >= 0 ? "+" : "") << eloHi << "])\n"
            << "  Stats : LOS=" << los << "% | z=" << std::setprecision(2) << zScore
            << " | SPRT LLR(0,+15)=" << llr15 << " (bounds [-2.94, +2.94])\n"
            << "  Depth : " << (aD / total) << " vs " << (bD / total)
            << " | Nodes: " << aN << " vs " << bN
            << " | AvgPlies: " << std::setprecision(1) << (double(totPlies) / total) << "\n"
            << "  Endings: Mate=" << reasons[0] << " AdjWin=" << reasons[1]
            << " Rep=" << reasons[2] << " AdjDraw=" << reasons[3] << " Limit=" << reasons[4]
            << std::endl;
}

// ============================================================================
// Fast SEE Exact Verification & Search Correctness Regression Suite
// ============================================================================
void runTestSEE() {
  Engine eng(EngineConfig{false, false, false, true, true, true, false, false, false, false, 32}, 1);
  Worker& w = *eng.mainWorker;
  uint64_t rng = 0x123456789abcdef0ULL;
  auto nextRng = [&]() -> uint64_t {
    rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
  };

  struct CapSample { std::array<int8_t, 90> b; int from; int to; };
  std::vector<CapSample> samples;
  samples.reserve(150000);

  // Harvest realistic capture positions from all 60 openings + 40-ply legal playouts
  for (int rep = 0; rep < 30 && samples.size() < 120000; rep++) {
    for (const auto& op : BASELINE_OPENINGS) {
      int side = 1;
      auto b = parseFen(START_FEN, side);
      for (const auto& uci : op) {
        uint16_t m = uciToMove(uci);
        b[m & 0x7f] = b[m >> 7]; b[m >> 7] = 0;
        side = -side;
      }
      for (int ply = 0; ply < 40; ply++) {
        w.initState(b.data());
        int ccnt = w.genCaptures(side, 0);
        std::vector<uint16_t> caps(w.moveStack, w.moveStack + ccnt);
        for (uint16_t m : caps) {
          if (isMoveLegal(w, side, m)) {
            samples.push_back({b, m >> 7, m & 0x7f});
          }
        }
        int acnt = w.genAllMoves(side, 0);
        std::vector<uint16_t> allm(w.moveStack, w.moveStack + acnt);
        std::vector<uint16_t> legal;
        for (uint16_t m : allm) if (isMoveLegal(w, side, m)) legal.push_back(m);
        if (legal.empty()) break;
        uint16_t pick = legal[nextRng() % legal.size()];
        b[pick & 0x7f] = b[pick >> 7]; b[pick >> 7] = 0;
        side = -side;
      }
    }
  }

  int mismatches = 0;
  const int thresholds[3] = {-100, 0, 100};
  for (const auto& s : samples) {
    w.initState(s.b.data());
    int refVal = w.seeReference(s.from, s.to);
    for (int t : thresholds) {
      bool fastOk = w.seeGE(s.from, s.to, t);
      bool refOk = (refVal >= t);
      if (fastOk != refOk) {
        mismatches++;
        if (mismatches == 1) {
          std::cout << "[SEE MISMATCH] from=" << s.from << "(p=" << int(s.b[s.from]) << ") to=" << s.to
                    << "(p=" << int(s.b[s.to]) << ") t=" << t << " ref=" << refVal << " fast=" << fastOk << std::endl;
          for (int sq = 0; sq < 90; sq++) if (s.b[sq]) std::cout << sq << ":" << int(s.b[sq]) << " ";
          std::cout << std::endl;
        }
      }
    }
  }

  // Speed benchmark on all samples at threshold 0
  uint64_t sinkFast = 0, sinkRef = 0;
  auto t1 = std::chrono::steady_clock::now();
  for (const auto& s : samples) {
    w.initState(s.b.data());
    sinkFast += w.seeGE(s.from, s.to, 0);
  }
  auto t2 = std::chrono::steady_clock::now();
  for (const auto& s : samples) {
    w.initState(s.b.data());
    sinkRef += (w.seeReference(s.from, s.to) >= 0);
  }
  auto t3 = std::chrono::steady_clock::now();
  double fastMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
  double refMs  = std::chrono::duration<double, std::milli>(t3 - t2).count();
  std::cout << "[TestSEE] samples=" << samples.size() << " checks=" << (samples.size() * 3)
            << " mismatches=" << mismatches
            << " | fast=" << std::fixed << std::setprecision(1) << fastMs << "ms"
            << " ref=" << refMs << "ms"
            << " speedup=" << std::setprecision(2) << (refMs / std::max(0.01, fastMs)) << "x"
            << " (sink=" << sinkFast << "/" << sinkRef << ")" << std::endl;
}

void runRegression() {
  EngineConfig v32{false, false, false, true, true, true, true, true, true, false, 32};
  Engine eng(v32, 1);
  Worker ref(&eng.tt, v32);

  // 1. Ultra-short budget (0ms and 1ms) across all 60 openings -> 100% legal non-null moves
  int shortFail = 0;
  for (int tms : {0, 1}) {
    for (const auto& op : BASELINE_OPENINGS) {
      int side = 1;
      auto b = parseFen(START_FEN, side);
      for (const auto& uci : op) {
        uint16_t m = uciToMove(uci);
        b[m & 0x7f] = b[m >> 7]; b[m >> 7] = 0;
        side = -side;
      }
      eng.clearTT();
      auto r = eng.search(b, side, tms, 10);
      ref.initState(b.data());
      if (!r.bestMove || !isMoveLegal(ref, side, r.bestMove)) shortFail++;
    }
  }

  // 2. QSearch in-check mate detection (depth=0 direct quiescence call on mated position)
  int side = 1;
  auto mateBoard = parseFen("R3k4/R8/9/9/9/9/9/9/9/4K4 b", side);
  ref.initState(mateBoard.data());
  ref.aborted = false;
  ref.deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  int qMateScore = ref.quiescence(side, -INF_SCORE, INF_SCORE, 0, ref.computeHash(mateBoard.data(), side));

  // 3. QSearch in-check non-capture evasion (Black king in check by rook on e7, only evasion is king move e9d9, no captures)
  auto evadeBoard = parseFen("4k4/9/4R4/9/9/9/9/9/9/4K4 b", side);
  ref.initState(evadeBoard.data());
  int qEvadeScore = ref.quiescence(side, -INF_SCORE, INF_SCORE, 0, ref.computeHash(evadeBoard.data(), side));

  std::cout << "[Regression] ultraShort(120pos,0/1ms)_fails=" << shortFail
            << " | qSearchCheckmateScore=" << qMateScore << (qMateScore < -MATE_SCORE + 100 ? " [PASS]" : " [FAIL]")
            << " | qSearchNonCapEvasionScore=" << qEvadeScore << (qEvadeScore > -MATE_SCORE + 100 ? " [PASS]" : " [FAIL]")
            << std::endl;
}

// ============================================================================
// NNUE Incremental Accumulator Exactness Test & Multi-Threaded Self-Play DataGen
// ============================================================================
void runTestNNUE(const std::string& path, EngineConfig cfg) {
  auto nw = std::make_shared<NNUEWeights>();
  if (!nw->load(path)) {
    std::cerr << "[TestNNUE] Failed to load: " << path << std::endl;
    std::exit(1);
  }
  Engine eng(cfg, 1, nw);
  Worker& w = *eng.mainWorker;
  std::mt19937_64 rng(20261221ULL);

  int checks = 0, mismatches = 0;
  int minSc = 999999, maxSc = -999999;
  for (size_t oi = 0; oi < BASELINE_OPENINGS.size(); oi++) {
    int side = 1;
    auto b = parseFen(START_FEN, side);
    for (const auto& uci : BASELINE_OPENINGS[oi]) {
      uint16_t m = uciToMove(uci);
      b[m & 0x7f] = b[m >> 7]; b[m >> 7] = 0;
      side = -side;
    }
    w.initState(b.data());
    for (int ply = 0; ply < 20; ply++) {
      int cnt = w.genAllMoves(side, 0);
      std::vector<uint16_t> legal;
      for (int i = 0; i < cnt; i++) if (isMoveLegal(w, side, w.moveStack[i])) legal.push_back(w.moveStack[i]);
      if (legal.empty()) break;
      uint16_t m = legal[rng() % legal.size()];
      int from = m >> 7, to = m & 0x7f, piece = w.board[from], cap = w.board[to];
      w.board[to] = static_cast<int8_t>(piece); w.board[from] = 0;
      int rf = T.SQ_ROW[from], cf = T.SQ_COL[from], rt = T.SQ_ROW[to], ct = T.SQ_COL[to];
      uint16_t bitCF = static_cast<uint16_t>(1u << cf), bitRF = static_cast<uint16_t>(1u << rf);
      uint16_t bitCT = static_cast<uint16_t>(1u << ct), bitRT = static_cast<uint16_t>(1u << rt);
      w.rowMask[rf] ^= bitCF; w.colMask[cf] ^= bitRF;
      if (cap == 0) { w.rowMask[rt] |= bitCT; w.colMask[ct] |= bitRT; }
      if (piece == R_KING) w.rKingSq = to; else if (piece == -R_KING) w.bKingSq = to;
      if (cap == R_KING) w.rKingSq = -1; else if (cap == -R_KING) w.bKingSq = -1;

      w.makeMoveList(from, to, piece, cap);
      // Skip evaluate() on some plies (ply % 3 == 1) to stress-test multi-ply lazy accumulator chains!
      if ((ply % 3) != 1) {
        int sc = w.evaluate(-side);
        int16_t ref0[NNUE_MAX_H], ref1[NNUE_MAX_H];
        int32_t pref0[NNUE_MAX_BUCKETS]{}, pref1[NNUE_MAX_BUCKETS]{};
        w.nnueRefreshPersp(0, ref0, pref0);
        w.nnueRefreshPersp(1, ref1, pref1);
        checks++;
        int stm = (-side == 1) ? 0 : 1;
        int bucket = nnueOutputBucket(w.redCount + w.blkCount, nw->numBuckets);
        int scScalar = std::clamp(nw->evaluateFromAccScalar(ref0, ref1, bucket, pref0, pref1), -MATE_SCORE + 1000, MATE_SCORE - 1000);
        if (stm == 1) scScalar = std::clamp(nw->evaluateFromAccScalar(ref1, ref0, bucket, pref1, pref0), -MATE_SCORE + 1000, MATE_SCORE - 1000);
        bool psqtDiff = nw->hasPsqt && (
            std::memcmp(pref0, w.psqtStack[w.accPly][0], NNUE_MAX_BUCKETS * sizeof(int32_t)) != 0 ||
            std::memcmp(pref1, w.psqtStack[w.accPly][1], NNUE_MAX_BUCKETS * sizeof(int32_t)) != 0);
        if (std::memcmp(ref0, w.accStack[w.accPly][0], static_cast<size_t>(nw->hidden) * sizeof(int16_t)) != 0 ||
            std::memcmp(ref1, w.accStack[w.accPly][1], static_cast<size_t>(nw->hidden) * sizeof(int16_t)) != 0 ||
            psqtDiff || sc != scScalar) {
          mismatches++;
        }
        minSc = std::min(minSc, sc);
        maxSc = std::max(maxSc, sc);
      }
      side = -side;
      continue;
      int sc = 0;
      minSc = std::min(minSc, sc);
      maxSc = std::max(maxSc, sc);
      side = -side;
    }
  }
  std::cout << "[TestNNUE] file=" << path << " F=" << nw->numFeats << " H=" << nw->hidden << " B=" << nw->numBuckets << " folded=" << (nw->folded ? 1 : 0) << " ka=" << (nw->includeEnemyKing ? 1 : 0) << " psqt=" << (nw->hasPsqt ? 1 : 0) << " fastMadd=" << (nw->fastMaddSafe ? 1 : 0) << " checks=" << checks
            << " mismatches=" << mismatches
            << " evalRange=[" << minSc << ", " << maxSc << "]"
            << (mismatches == 0 ? " [PASS]" : " [FAIL]") << std::endl;
}

void runDataGen(EngineConfig cfg, int totalGames, int searchDepth, int workers, const std::string& outPath, std::shared_ptr<NNUEWeights> nnue = nullptr) {
  auto t0 = std::chrono::steady_clock::now();
  workers = std::max(1, workers);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> totalPos{0};
  std::mutex ioMtx;
  std::ofstream fout(outPath, std::ios::binary | std::ios::app);
  if (!fout.is_open()) {
    std::cerr << "[DataGen] Cannot open output: " << outPath << std::endl;
    return;
  }

  auto workerFn = [&](int tid) {
    Engine eng(cfg, 1, nnue);
    Worker ref(&eng.tt, eng.cfg);
    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL ^ (static_cast<uint64_t>(tid + 1) * 1337ULL) ^
                        static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::vector<DataGenRecord> gameRecs;
    gameRecs.reserve(160);

    while (true) {
      int gIdx = nextGame.fetch_add(1);
      if (gIdx >= totalGames) break;

      eng.clearTT();
      gameRecs.clear();
      int side = 1;
      auto b = parseFen(START_FEN, side);
      std::vector<uint64_t> hist;

      const auto& op = BASELINE_OPENINGS[rng() % BASELINE_OPENINGS.size()];
      for (const auto& uci : op) {
        uint16_t m = uciToMove(uci);
        b[m & 0x7f] = b[m >> 7]; b[m >> 7] = 0;
        side = -side;
        hist.push_back(ref.computeHash(b.data(), side));
      }
      int randPlies = 2 + static_cast<int>(rng() % 4);
      for (int rp = 0; rp < randPlies; rp++) {
        ref.initState(b.data());
        int cnt = ref.genAllMoves(side, 0);
        std::vector<uint16_t> legal;
        for (int i = 0; i < cnt; i++) if (isMoveLegal(ref, side, ref.moveStack[i])) legal.push_back(ref.moveStack[i]);
        if (legal.empty()) break;
        uint16_t pick = legal[rng() % legal.size()];
        b[pick & 0x7f] = b[pick >> 7]; b[pick >> 7] = 0;
        side = -side;
        hist.push_back(ref.computeHash(b.data(), side));
      }

      int wdl = 0, noCap = 0, winStreakR = 0, winStreakB = 0;
      for (int ply = static_cast<int>(hist.size()); ply < 200; ply++) {
        ref.initState(b.data());
        if (!hasAnyLegalMove(ref, side)) { wdl = -side; break; }
        bool inChk = ref.isInCheckFast(side);
        auto res = eng.search(b, side, 2500, searchDepth, hist);
        if (!res.bestMove) { wdl = -side; break; }

        int from = res.bestMove >> 7, to = res.bestMove & 0x7f;
        bool isCap = (b[to] != 0);
        if (!inChk && !isCap && std::abs(res.score) < 6000) {
          DataGenRecord rec{};
          std::memcpy(rec.board, b.data(), 90);
          rec.side = static_cast<int8_t>(side);
          rec.wdl = 0;
          rec.score = static_cast<int16_t>(std::clamp(res.score, -10000, 10000));
          rec.ply = static_cast<int16_t>(ply);
          gameRecs.push_back(rec);
        }

        int redSc = (side == 1) ? res.score : -res.score;
        if (redSc >= 900) { winStreakR++; winStreakB = 0; }
        else if (redSc <= -900) { winStreakB++; winStreakR = 0; }
        else { winStreakR = 0; winStreakB = 0; }
        if (winStreakR >= 5) { wdl = 1; break; }
        if (winStreakB >= 5) { wdl = -1; break; }

        b[to] = b[from]; b[from] = 0;
        noCap = isCap ? 0 : (noCap + 1);
        side = -side;
        uint64_t h = ref.computeHash(b.data(), side);
        int reps = 0;
        for (uint64_t ph : hist) if (ph == h) reps++;
        hist.push_back(h);
        if (reps >= 2 || noCap >= 80) { wdl = 0; break; }
      }

      for (auto& rec : gameRecs) rec.wdl = static_cast<int8_t>(wdl);
      if (!gameRecs.empty()) {
        std::lock_guard<std::mutex> lk(ioMtx);
        fout.write(reinterpret_cast<const char*>(gameRecs.data()),
                   static_cast<std::streamsize>(gameRecs.size() * sizeof(DataGenRecord)));
        uint64_t np = totalPos.fetch_add(gameRecs.size()) + gameRecs.size();
        if ((gIdx + 1) % 50 == 0 || gIdx + 1 == totalGames) {
          auto sec = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count());
          std::cout << "[DataGen] game=" << (gIdx + 1) << "/" << totalGames
                    << " positions=" << np << " (" << (np / sec) << " pos/s)" << std::endl;
        }
      }
    }
  };

  std::vector<std::thread> ths;
  for (int t = 0; t < workers; t++) ths.emplace_back(workerFn, t);
  for (auto& th : ths) th.join();
  fout.flush();
  auto sec = std::max<int64_t>(1, std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - t0).count());
  std::cout << "[DataGen DONE] games=" << totalGames << " positions=" << totalPos.load()
            << " time=" << sec << "s file=" << outPath << std::endl;
}

// ============================================================================
// Benchmark & Exact Endgame / Proof Verification
// ============================================================================
void runBench(EngineConfig cfg, int threads, std::shared_ptr<NNUEWeights> nnue = nullptr) {
  Engine eng(cfg, threads, nnue);
  const std::vector<std::pair<std::string, std::string>> suite = {
    {"StartPos", START_FEN},
    {"Midgame_1", "r1bakab1r/9/1cn4c1/p1p1p1p1p/9/2P6/P3P1P1P/1C2C1N2/9/RNBAKAB1R w"},
    {"Tactical_1", "2bakab2/9/2n1c1n2/p1p1p3p/6p2/2P3P2/P3P3P/1C2C1N2/4K4/RNBA1AB1R w"}
  };
  uint64_t totNodes = 0;
  int totMs = 0;
  for (const auto& [name, fen] : suite) {
    eng.clearTT();
    int side = 1;
    auto b = parseFen(fen, side);
    auto r = eng.search(b, side, 300, 24);
    totNodes += r.nodes; totMs += r.timeMs;
    std::cout << "[Bench " << name << "] best=" << moveToUci(r.bestMove)
              << " score=" << r.score << " depth=" << r.depth
              << " nodes=" << r.nodes << " time=" << r.timeMs << "ms"
              << " nps=" << (r.nodes * 1000ULL / r.timeMs) << std::endl;
  }
  std::cout << "==> TOTAL NPS (" << threads << "T): " << (totNodes * 1000ULL / std::max(1, totMs))
            << " nodes/sec" << std::endl;
}

void runVerifyEndgames(EngineConfig cfg) {
  Engine eng(cfg, 1);
  struct EG { std::string name, fen; int maxDepth; };
  const std::vector<EG> tests = {
    {"DoubleRookMate",  "4k4/9/2R6/3R5/9/9/9/9/9/4K4 w", 8},
    {"WocaoHorseMate",  "3ak4/4a4/9/1N7/9/9/9/9/9/4K1R2 w", 8},
    {"RookVsAdvisor",   "3k5/4a4/9/9/2R6/9/9/9/9/4K4 w", 10},
    {"IronBoltMate",    "3k5/4a4/3a5/9/9/2C6/9/9/9/3K1R3 w", 6},
    {"Drive_S49_e8e7",  "9/9/4k4/2R3p1p/2b6/9/p5P1P/4B4/4K4/3A1c1N1 w", 12},
    {"Drive_U3_f0f6",   "9/9/3k5/5cp1p/2R6/9/p5P1P/4B4/4K4/3A3N1 w", 16}
  };
  for (const auto& t : tests) {
    eng.clearTT();
    int side = 1;
    auto b = parseFen(t.fen, side);
    auto r = eng.search(b, side, 1000, t.maxDepth, {}, true);
    std::cout << "[Solve " << t.name << "] best=" << moveToUci(r.bestMove)
              << " score=" << r.score << " depth=" << r.depth
              << " nodes=" << r.nodes << " time=" << r.timeMs << "ms"
              << (r.score > MATE_SCORE - 100 ? " [EXACT MATE]" : "") << std::endl;
  }
}

// ============================================================================
// UCCI / UCI Protocol Loop
// ============================================================================
void runUciLoop(EngineConfig cfg) {
  Engine eng(cfg, 1);
  int side = 1;
  auto board = parseFen(START_FEN, side);
  std::vector<uint64_t> hist;
  Worker ref(&eng.tt, eng.cfg);

  std::string line;
  while (std::getline(std::cin, line)) {
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd == "uci" || cmd == "ucci") {
      std::cout << "id name XiangqiAI-v39-NNUE-CPP\n";
      std::cout << "id author Gemini-Arena\n";
      std::cout << "option name Hash type spin default 64 min 1 max 1024\n";
      std::cout << "option name Threads type spin default 1 min 1 max 32\n";
      std::cout << "option name EvalFile type string default \n";
      std::cout << (cmd == "ucci" ? "ucciok\n" : "uciok\n") << std::flush;
    } else if (cmd == "isready") {
      std::cout << "readyok\n" << std::flush;
    } else if (cmd == "ucinewgame") {
      eng.clearTT();
    } else if (cmd == "setoption") {
      std::string tok, name, val;
      while (iss >> tok) {
        if (tok == "name") iss >> name;
        else if (tok == "value") iss >> val;
      }
      if (name == "Hash" && !val.empty()) eng.setHash(std::stoul(val));
      else if (name == "Threads" && !val.empty()) eng.threads = std::max(1, std::stoi(val));
      else if (name == "EvalFile" && !val.empty()) eng.loadNNUE(val);
    } else if (cmd == "position") {
      std::string tok;
      iss >> tok;
      hist.clear();
      if (tok == "startpos") {
        board = parseFen(START_FEN, side);
      } else if (tok == "fen") {
        std::string fen, part;
        int parts = 0;
        while (parts < 2 && iss >> part) {
          if (!fen.empty()) fen += ' ';
          fen += part;
          parts++;
        }
        board = parseFen(fen, side);
      }
      while (iss >> tok && tok != "moves") {}
      if (tok == "moves") {
        while (iss >> tok) {
          uint16_t m = uciToMove(tok);
          if (m) {
            int from = m >> 7, to = m & 0x7f;
            board[to] = board[from]; board[from] = 0;
            side = -side;
            hist.push_back(ref.computeHash(board.data(), side));
          }
        }
      }
    } else if (cmd == "go") {
      int movetime = 1000, maxDepth = 28;
      std::string tok;
      while (iss >> tok) {
        if (tok == "movetime") iss >> movetime;
        else if (tok == "depth") { iss >> maxDepth; movetime = 60000; }
      }
      auto r = eng.search(board, side, movetime, maxDepth, hist, false, true);
      std::cout << "bestmove " << moveToUci(r.bestMove) << "\n" << std::flush;
    } else if (cmd == "bench") {
      runBench(eng.cfg, eng.threads);
    } else if (cmd == "quit" || cmd == "bye") {
      break;
    }
  }
}

} // namespace xiangqi

int main(int argc, char** argv) {
  using namespace xiangqi;
  EngineConfig defaultCfg;
  defaultCfg.twoWayTT = false;
  defaultCfg.qSearchTT = false;
  defaultCfg.lmrImproving = false;
  defaultCfg.corrHist = true;
  defaultCfg.searchFix = true;
  defaultCfg.fastSEE = false;
  defaultCfg.v33Opt = true;
  defaultCfg.v34Search = false;
  defaultCfg.v34MultiCorr = true;
  defaultCfg.v35NnueSearch = true;
  defaultCfg.hashMB = 64;

  if (argc >= 2) {
    std::string mode = argv[1];
    if (mode == "--bench") {
      int threads = (argc >= 3) ? std::stoi(argv[2]) : 1;
      std::shared_ptr<NNUEWeights> nw = nullptr;
      if (argc >= 4) {
        nw = std::make_shared<NNUEWeights>();
        if (!nw->load(argv[3])) { std::cerr << "Failed to load NNUE: " << argv[3] << std::endl; return 1; }
        std::cout << "[Bench] Loaded NNUE: " << argv[3] << " (H=" << nw->hidden << ", B=" << nw->numBuckets << ", fastMadd=" << (nw->fastMaddSafe ? 1 : 0) << ")" << std::endl;
      }
      runBench(defaultCfg, threads, nw);
      return 0;
    }
    if (mode == "--bench-v33") {
      EngineConfig c32 = defaultCfg; c32.v33Opt = false;
      EngineConfig c33 = defaultCfg; c33.v33Opt = true;
      std::cout << "--- v32 ---" << std::endl; runBench(c32, 1);
      std::cout << "--- v33 ---" << std::endl; runBench(c33, 1);
      return 0;
    }
    if (mode == "--verify") {
      runVerifyEndgames(defaultCfg);
      return 0;
    }
    if (mode == "--test-nnue" && argc >= 3) {
      runTestNNUE(argv[2], defaultCfg);
      return 0;
    }
    if (mode == "--datagen") {
      int games = (argc >= 3) ? std::stoi(argv[2]) : 500;
      int depth = (argc >= 4) ? std::stoi(argv[3]) : 6;
      int workers = (argc >= 5) ? std::stoi(argv[4]) : 2;
      std::string outPath = (argc >= 6) ? argv[5] : "train.xqd";
      std::shared_ptr<NNUEWeights> nw = nullptr;
      if (argc >= 7 && std::string(argv[6]).size() > 0 && std::string(argv[6]) != "none") {
        nw = std::make_shared<NNUEWeights>();
        if (!nw->load(argv[6])) { std::cerr << "Failed to load NNUE for datagen: " << argv[6] << std::endl; return 1; }
        std::cout << "[DataGen] Using NNUE evaluator: " << argv[6] << " (H=" << nw->hidden << ", B=" << nw->numBuckets << ")" << std::endl;
      }
      runDataGen(defaultCfg, games, depth, workers, outPath, nw);
      return 0;
    }
    if (mode == "--validate-openings") {
      validateOpenings(defaultCfg);
      return 0;
    }
    if (mode == "--test-see") {
      runTestSEE();
      return 0;
    }
    if (mode == "--regression") {
      runRegression();
      return 0;
    }
    if (mode == "--baseline" || mode == "--arena") {
      std::string which = (argc >= 3) ? argv[2] : "v32";
      int numOpenings = (argc >= 4) ? std::stoi(argv[3]) : 60;
      int timeMs = (argc >= 5) ? std::stoi(argv[4]) : 50;
      int workers = (argc >= 6) ? std::stoi(argv[5]) : 2;
      std::string logPath = (argc >= 7) ? argv[6] : "";
      EngineConfig v30{false, false, false, false, false, false, false, false, false, false, 32};
      EngineConfig v31{false, false, false, true,  false, false, false, false, false, false, 32};
      EngineConfig v32_fix{false, false, false, true, true, false, false, false, false, false, 32};
      EngineConfig v32_see{false, false, false, true, false, true, false, false, false, false, 32};
      EngineConfig v32_all{false, false, false, true, true, true, false, false, false, false, 32};
      EngineConfig v33_spd{false, false, false, true, true, false, true, false, false, false, 32};
      EngineConfig v34_srch{false, false, false, true, true, false, true, true, false, false, 32};
      EngineConfig v34_mc{false, false, false, true, true, false, true, false, true, false, 32};
      EngineConfig v34_all{false, false, false, true, true, false, true, true, true, false, 32};
      EngineConfig v35_ns{false, false, false, true, true, false, true, false, true, true, 32};
      if (which == "corr") runBaselineMatch("v31_CorrHist", v31, "v30_cpp", v30, numOpenings, timeMs, workers, logPath);
      else if (which == "fix") runBaselineMatch("v32_SearchFix", v32_fix, "v31_cpp", v31, numOpenings, timeMs, workers, logPath);
      else if (which == "see") runBaselineMatch("v32_FastSEE", v32_see, "v31_cpp", v31, numOpenings, timeMs, workers, logPath);
      else if (which == "v32") runBaselineMatch("v32_Fix+SEE", v32_all, "v31_cpp", v31, numOpenings, timeMs, workers, logPath);
      else if (which == "v33") runBaselineMatch("v33_SpeedRef", v33_spd, "v32_cpp", v32_fix, numOpenings, timeMs, workers, logPath);
      else if (which == "v34s") runBaselineMatch("v34_DeepSearch", v34_srch, "v33_cpp", v33_spd, numOpenings, timeMs, workers, logPath);
      else if (which == "v34m") runBaselineMatch("v34_MultiCorr", v34_mc, "v33_cpp", v33_spd, numOpenings, timeMs, workers, logPath);
      else if (which == "v34") runBaselineMatch("v34_All", v34_all, "v32_cpp", v32_fix, numOpenings, timeMs, workers, logPath);
      else if (which == "v33m") runBaselineMatch("v33_Speed+MultiCorr", v34_mc, "v32_cpp", v32_fix, numOpenings, timeMs, workers, logPath);
      else if (which == "nnue" && argc >= 8) {
        auto nw = std::make_shared<NNUEWeights>();
        if (!nw->load(argv[7])) { std::cerr << "Failed to load NNUE: " << argv[7] << std::endl; return 1; }
        runBaselineMatch("v35_NNUE", defaultCfg, "v33_HCE", v34_mc, numOpenings, timeMs, workers, logPath, nw, nullptr);
      }
      else if (which == "nnue2" && argc >= 9) {
        auto nwA = std::make_shared<NNUEWeights>();
        auto nwB = std::make_shared<NNUEWeights>();
        if (!nwA->load(argv[7])) { std::cerr << "Failed to load NNUE A: " << argv[7] << std::endl; return 1; }
        if (!nwB->load(argv[8])) { std::cerr << "Failed to load NNUE B: " << argv[8] << std::endl; return 1; }
        runBaselineMatch("NNUE_A", defaultCfg, "NNUE_B", v34_mc, numOpenings, timeMs, workers, logPath, nwA, nwB);
      }
      else if (which == "nnue-fair" && argc >= 9) {
        auto nwA = std::make_shared<NNUEWeights>();
        auto nwB = std::make_shared<NNUEWeights>();
        if (!nwA->load(argv[7])) { std::cerr << "Failed to load NNUE A: " << argv[7] << std::endl; return 1; }
        if (!nwB->load(argv[8])) { std::cerr << "Failed to load NNUE B: " << argv[8] << std::endl; return 1; }
        runBaselineMatch("NNUE_A", defaultCfg, "NNUE_B", defaultCfg, numOpenings, timeMs, workers, logPath, nwA, nwB);
      }
      else if (which == "v35search" && argc >= 8) {
        auto nw = std::make_shared<NNUEWeights>();
        if (!nw->load(argv[7])) { std::cerr << "Failed to load NNUE: " << argv[7] << std::endl; return 1; }
        runBaselineMatch("v35_NnueSearch", v35_ns, "v34_Search", v34_mc, numOpenings, timeMs, workers, logPath, nw, nw);
      }
      else if (which == "self") runBaselineMatch("v31_A", v31, "v31_B", v31, numOpenings, timeMs, workers, logPath);
      return 0;
    }
  }

  runUciLoop(defaultCfg);
  return 0;
}
