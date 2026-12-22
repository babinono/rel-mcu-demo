// Top-level SRAM macro: array + ECC on the read/write path + scrubber,
// behind a simple word-level port (addr selects one of ROWS*WORDS_PER_ROW
// 32-bit logical words; ECC check bits are added/removed transparently).
//
// Write: encode wdata -> splice the new 39-bit codeword into the
// addressed row's current (combinationally-read) contents -> write the
// whole row back, same cycle (the array's read is zero-latency/async, so
// read-before-write splicing needs no extra state).
// Read: decode the addressed word's codeword; rdata is the corrected data,
// err_corrected/err_uncorrectable report the ECC outcome for that read.
//
// Bus arbitration (documented simplification, not hidden): the external
// port has absolute priority on WRITES. On cycles where the scrubber wants
// the bus (scrub_req) and the external port is not writing, the scrubber's
// row_addr wins instead of the external port's -- an external READ issued
// on the very same cycle would see the scrubber's row, not its own. This
// is the normal single-port-SRAM constraint (real macros either stall or
// require the caller to pause the scrubber for precise read timing);
// tb_macro.sv pauses the scrubber before its final read-every-word pass to
// avoid the race entirely.
`timescale 1ps/1fs

module sram_macro_top #(
    parameter int ROWS            = 8,
    parameter int WORDS_PER_ROW   = 4,
    parameter int COLS_PER_WORD   = 39,  // == N_TOTAL
    parameter int INTERLEAVE      = 4,
    parameter int SCRUB_INTERVAL_CYCLES = 16
) (
    input  logic clk,
    input  logic rst_n,

    // Simple external word-level port.
    input  logic                                   we,
    input  logic [$clog2(ROWS*WORDS_PER_ROW)-1:0]  addr,
    input  logic [31:0]                            wdata,
    output logic [31:0]                            rdata,
    output logic                                   err_corrected,
    output logic                                   err_uncorrectable,

    input  logic        scrub_enable,
    output logic [15:0] words_corrected,
    output logic [15:0] words_uncorrectable,
    // High while the scrubber is reading/writing a row (ST_SCAN/ST_WRITE):
    // a caller that issues `we` on a cycle where this is also high will
    // have its write win the array port (see arbitration comment above),
    // but the scrubber will then decode/correct THE WRONG ROW that cycle
    // (it reads whatever row_addr is on the array bus, which the write
    // just took over). This is a real race, not just a read-timing
    // nuisance: callers that run the scrubber concurrently with writes
    // MUST check this signal and stall their write for a cycle when it is
    // high. tb_macro.sv does exactly that.
    output logic         scrub_req_out,

    // Testbench-only charge-injection hooks (addressed by PHYSICAL row/col;
    // not part of the macro's normal read/write interface).
    input  logic                                          inj_trig,
    input  logic [$clog2(ROWS)-1:0]                        inj_row,
    input  logic [$clog2(WORDS_PER_ROW*COLS_PER_WORD)-1:0] inj_physical_col,
    input  real                                            inj_charge_fC
);

    localparam int RA_W = $clog2(ROWS);
    localparam int ROW_BITS = WORDS_PER_ROW * COLS_PER_WORD;

    logic [RA_W-1:0] ext_row;
    logic [$clog2(WORDS_PER_ROW)-1:0] ext_word;
    assign ext_row  = addr / WORDS_PER_ROW[$bits(addr)-1:0];
    assign ext_word = addr % WORDS_PER_ROW[$bits(addr)-1:0];

    // ---- Array port mux (arbitration) ----
    logic                 array_we;
    logic [RA_W-1:0]      array_row_addr;
    logic [ROW_BITS-1:0]  array_wdata_row;
    logic [ROW_BITS-1:0]  array_rdata_row;

    logic                 scrub_req, scrub_we;
    logic [RA_W-1:0]      scrub_row_addr;
    assign scrub_req_out = scrub_req;
    logic [ROW_BITS-1:0]  scrub_wdata_row;

    always_comb begin
        if (we) begin
            array_we       = 1'b1;
            array_row_addr = ext_row;
        end else if (scrub_we) begin
            array_we       = 1'b1;
            array_row_addr = scrub_row_addr;
        end else if (scrub_req) begin
            array_we       = 1'b0;
            array_row_addr = scrub_row_addr;
        end else begin
            array_we       = 1'b0;
            array_row_addr = ext_row;
        end
    end

    // Write-data mux: an external write splices into the row this array
    // read (at array_row_addr == ext_row that same cycle) returns; a
    // scrubber write uses its own already-corrected row.
    logic [38:0] ext_encoded_codeword;
    always_comb begin
        array_wdata_row = array_rdata_row;
        array_wdata_row[ext_word*COLS_PER_WORD +: COLS_PER_WORD] = ext_encoded_codeword;
        if (!we && scrub_we) array_wdata_row = scrub_wdata_row;
    end

    sram_array_rnm #(
        .ROWS(ROWS), .WORDS_PER_ROW(WORDS_PER_ROW),
        .COLS_PER_WORD(COLS_PER_WORD), .INTERLEAVE(INTERLEAVE)
    ) u_array (
        .clk(clk), .rst_n(rst_n),
        .we(array_we), .row_addr(array_row_addr),
        .wdata_row(array_wdata_row), .rdata_row(array_rdata_row),
        .inj_trig(inj_trig), .inj_row(inj_row),
        .inj_physical_col(inj_physical_col), .inj_charge_fC(inj_charge_fC)
    );

    // External port's own ECC instance: encoder side used on writes,
    // decoder side used on reads (independent combinational paths in one
    // instance -- see ecc_hsiao_39_32.sv).
    ecc_hsiao_39_32 u_ext_ecc (
        .data_in(wdata),
        .codeword_out(ext_encoded_codeword),
        .codeword_in(array_rdata_row[ext_word*COLS_PER_WORD +: COLS_PER_WORD]),
        .data_out(rdata),
        .single_err_corrected(err_corrected),
        .double_err_detected(err_uncorrectable)
    );

    scrubber #(
        .ROWS(ROWS), .WORDS_PER_ROW(WORDS_PER_ROW),
        .COLS_PER_WORD(COLS_PER_WORD), .INTERVAL_CYCLES(SCRUB_INTERVAL_CYCLES)
    ) u_scrubber (
        .clk(clk), .rst_n(rst_n), .enable(scrub_enable),
        .scrub_req(scrub_req), .scrub_we(scrub_we), .scrub_row_addr(scrub_row_addr),
        .scrub_wdata_row(scrub_wdata_row), .scrub_rdata_row(array_rdata_row),
        .words_corrected(words_corrected), .words_uncorrectable(words_uncorrectable)
    );

endmodule
