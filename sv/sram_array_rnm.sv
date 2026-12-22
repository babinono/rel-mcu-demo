// ROWS x COLS array of rnm_cell behavioral cells, with the SAME physical
// <-> logical bit-interleave mapping as mcu/interleave.py's InterleaveMap:
// within one physical row, adjacent BIT positions of the same logical word
// sit INTERLEAVE physical columns apart (words grouped into chunks of
// INTERLEAVE words). See mcu/interleave.py for the Python side of this
// mapping; the formula below is transcribed by hand (small enough to keep
// in sync by inspection -- unlike the H matrix, which is large enough to
// warrant the generated include file).
//
// Default geometry: 8 rows x 156 columns = 4 words of 39 bits per row (a
// small array sized for simulation speed, distinct from the main Python
// model's 32 x 312 default -- see config.yaml / scripts/export_events_for_sv.py).
//
// Row-granularity read/write: one clock writes/reads all WORDS_PER_ROW
// codewords of a row at once. wdata_row/rdata_row are in LOGICAL (word,bit)
// order: bit index = word*COLS_PER_WORD + bit.
//
// `inj_*` ports are testbench-only charge-injection hooks (addressed by
// PHYSICAL row/column, matching the event-file format from
// scripts/export_events_for_sv.py) -- not part of the macro's normal
// read/write interface (see sram_macro_top.sv).
`timescale 1ps/1fs

module sram_array_rnm #(
    parameter int ROWS           = 8,
    parameter int WORDS_PER_ROW  = 4,
    parameter int COLS_PER_WORD  = 39,
    parameter int INTERLEAVE     = 4   // in {1, 2, 4} per the brief
) (
    input  logic clk,
    input  logic rst_n,

    input  logic                                         we,
    input  logic [$clog2(ROWS)-1:0]                       row_addr,
    input  logic [WORDS_PER_ROW*COLS_PER_WORD-1:0]        wdata_row, // logical order
    output logic [WORDS_PER_ROW*COLS_PER_WORD-1:0]        rdata_row, // logical order

    // Testbench-only charge injection, addressed by PHYSICAL (row, col).
    input  logic                                          inj_trig,
    input  logic [$clog2(ROWS)-1:0]                        inj_row,
    input  logic [$clog2(WORDS_PER_ROW*COLS_PER_WORD)-1:0] inj_physical_col,
    input  real                                            inj_charge_fC
);

    localparam int COLS = WORDS_PER_ROW * COLS_PER_WORD;

    // Per-instance read bits and upset flags, indexed [row][word][bit] in
    // the SAME logical layout as wdata_row/rdata_row, for the row-select
    // mux below and for the scrubber/testbench to inspect upsets.
    logic bit_out_arr [0:ROWS-1][0:WORDS_PER_ROW-1][0:COLS_PER_WORD-1];
    logic upset_arr   [0:ROWS-1][0:WORDS_PER_ROW-1][0:COLS_PER_WORD-1];

    genvar gr, gw, gb;
    generate
        for (gr = 0; gr < ROWS; gr = gr + 1) begin : g_row
            for (gw = 0; gw < WORDS_PER_ROW; gw = gw + 1) begin : g_word
                for (gb = 0; gb < COLS_PER_WORD; gb = gb + 1) begin : g_bit
                    // Same formula as mcu.interleave.InterleaveMap: chunk
                    // words into groups of INTERLEAVE; within a chunk,
                    // column = chunk_base + bit*INTERLEAVE + offset.
                    localparam int CHUNK      = gw / INTERLEAVE;
                    localparam int OFFSET     = gw % INTERLEAVE;
                    localparam int CHUNK_BASE = CHUNK * INTERLEAVE * COLS_PER_WORD;
                    localparam int COL        = CHUNK_BASE + gb * INTERLEAVE + OFFSET;

                    logic cell_we, cell_inj_trig;
                    assign cell_we       = we && (row_addr == gr[$clog2(ROWS)-1:0]);
                    assign cell_inj_trig = inj_trig && (inj_row == gr[$clog2(ROWS)-1:0])
                                           && (inj_physical_col == COL[$clog2(COLS)-1:0]);

                    rnm_cell u_cell (
                        .clk(clk), .rst_n(rst_n),
                        .we(cell_we),
                        .wdata(wdata_row[gw*COLS_PER_WORD + gb]),
                        .inj_trig(cell_inj_trig),
                        .inj_charge_fC(inj_charge_fC),
                        .bit_out(bit_out_arr[gr][gw][gb]),
                        .upset(upset_arr[gr][gw][gb]),
                        .q(), .qb()
                    );
                end
            end
        end
    endgenerate

    always_comb begin
        for (int w = 0; w < WORDS_PER_ROW; w++) begin
            for (int b = 0; b < COLS_PER_WORD; b++) begin
                rdata_row[w*COLS_PER_WORD + b] = bit_out_arr[row_addr][w][b];
            end
        end
    end

endmodule
