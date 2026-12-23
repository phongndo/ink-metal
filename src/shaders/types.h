// Shared between C++ and Metal.
#pragma once
#ifndef __METAL_VERSION__
#include <cstdint>
#endif

enum {
    HIDDEN = 2304,
    HEADS = 24,
    KV_HEADS = 8,
    HEAD_DIM = 128,
    REL_DIM = 16,
    REL_EXTENT = 1024, // also the sliding window
    LOOP_RANK = 64,
    QKV_DIM = 3072,     // HEADS * HEAD_DIM
    KV_DIM = 1024,      // KV_HEADS * HEAD_DIM
    MAX_ROWS = 4096,    // tokens in one pass
    SAVE_ROWS = 16,     // tokens in one pass whose convolution inputs can be rolled back
    SAVE_SLOTS = 64,    // four passes of SAVE_ROWS: the last three accepted tokens always survive
    WINDOW_RING = 8192, // keys a sliding layer keeps: turns shorter than this less REL_EXTENT can be undone
};

// Offsets into one saved row of convolution inputs.
enum { SAVE_K = 0, SAVE_V = 1024, SAVE_ATTN = 2048, SAVE_MLP = 4352, SAVE_WIDTH = 6656 };

// Written by the CPU before a pass is committed; everything the kernels need to know about its tokens.
struct Pass {
    uint32_t rows;
    uint32_t base;             // physical KV index of row 0; every key below it is committed
    int32_t prev[MAX_ROWS][3]; // the tokens 1, 2, 3 back: a row of this pass, or ~slot of a saved row
    int32_t save[MAX_ROWS];    // slot that keeps this row's convolution inputs, or -1
    uint32_t pos[MAX_ROWS];
    uint32_t token[MAX_ROWS];
    uint32_t sees[SAVE_ROWS]; // tree passes: the rows of this pass that row r attends to, itself included
    uint32_t tree;            // 0: rows form a chain
    uint32_t moves;           // keys accepted in the last pass that must move down, from ... to move_to and up
    uint32_t move_to;
    uint32_t move_from[SAVE_ROWS];
};

struct MixP {
    uint32_t block[4]; // buffers of the completed blocks
    uint32_t store;    // block buffer that receives the normalised partial sum, or ~0
    uint32_t bank[2];  // block buffers with the previous loop pass's messages
    uint32_t saved;    // where the arriving output is kept in a saved row
};

// Where each product that attention needs starts in a row; the last two exist in full-attention layers only.
enum { P_Q = 0, P_R = 3072, P_K = 3456, P_V = 4480, P_GATE = 5504, P_SINK = 8576, P_DK = 8608, P_DV = 8640 };

struct AttnP {
    uint32_t cap;    // physical keys per head
    uint32_t window; // keys a row may look back, itself included; 0 for all
    uint32_t splits; // threadgroups that share the keys of one head
    uint32_t width;  // of a row of products
};

// The DFlash2 drafter: one block of rows, the last accepted token followed by masks.
enum {
    DRAFT_LAYERS = 5,
    DRAFT_BLOCK = 8,
    DRAFT_DEPTH = 7, // tokens proposed after the anchor
    DRAFT_TOP = 16,  // candidates per depth
    DRAFT_TAPS = 4,
    DRAFT_HEADS = 32,
    DRAFT_INNER = 6912,
    DRAFT_GROUPS = 144, // channels share convolution taps in groups of 16
    DRAFT_RANK = 256,
    DRAFT_WINDOW = 2048, // its layers 0, 2 and 4 attend to fewer context rows than this, layers 1 and 3 to all
    DRAFT_RING = 10240,  // context rows the former keep: DRAFT_WINDOW and what WINDOW_RING lets us undo
    MASK_TOKEN = 200056,
    VALID_TOKENS = 200058
};

// Where a layer keeps its keys and values, in rows of one head, and how far back it looks.
struct DraftLayer {
    uint32_t start, cap, window;
    float turn; // the rotary embedding turns channel j by 2^(j * turn) per position
};

// Written by the CPU before the draft is committed.
struct DraftPass {
    uint32_t anchor, position;      // the last accepted token and where it is
    uint32_t base;                  // position of the first context row to add
    DraftLayer layer[DRAFT_LAYERS]; // never changes
};

// Which layers' keys and values `context_store` stores.
struct DraftStore {
    uint32_t first, count, skip;
};
