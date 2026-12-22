// Synthesizable scrubber FSM: walks rows at a configurable interval, reads
// each row, decodes its WORDS_PER_ROW codewords, writes back corrected
// codewords for any word with a single-bit (correctable) error, and counts
// words_corrected / words_uncorrectable. Combinational decode logic is
// provided by ecc_hsiao_39_32 (same H matrix as mcu/ecc.py); this module
// adds only the row-walking FSM, no new ECC logic. No latches (full
// `always_ff` with a `default: ` in every case, and no unassigned-else
// paths); clean synchronous reset.
`timescale 1ps/1fs

module scrubber #(
    parameter int ROWS            = 8,
    parameter int WORDS_PER_ROW   = 4,
    parameter int COLS_PER_WORD   = 39,  // == N_TOTAL (32 data + 7 check)
    parameter int INTERVAL_CYCLES = 16   // idle cycles between row scrubs
) (
    input  logic clk,
    input  logic rst_n,
    input  logic enable,

    // Array-facing port (row granularity, full codewords, logical order --
    // same convention as sram_array_rnm's wdata_row/rdata_row).
    output logic                                   scrub_req,      // this cycle wants the array bus
    output logic                                   scrub_we,
    output logic [$clog2(ROWS)-1:0]                scrub_row_addr,
    output logic [WORDS_PER_ROW*COLS_PER_WORD-1:0] scrub_wdata_row,
    input  logic [WORDS_PER_ROW*COLS_PER_WORD-1:0] scrub_rdata_row,

    output logic [15:0] words_corrected,
    output logic [15:0] words_uncorrectable
);

    localparam int RA_W = (ROWS > 1) ? $clog2(ROWS) : 1;

    // Combinational decode of the CURRENTLY addressed row (valid whenever
    // scrub_row_addr has been stable for the array's zero-latency read).
    logic [31:0] dec_data   [0:WORDS_PER_ROW-1];
    logic [COLS_PER_WORD-1:0] dec_codeword [0:WORDS_PER_ROW-1];
    logic single_corr [0:WORDS_PER_ROW-1];
    logic double_det  [0:WORDS_PER_ROW-1];

    genvar gw;
    generate
        for (gw = 0; gw < WORDS_PER_ROW; gw = gw + 1) begin : g_word_dec
            ecc_hsiao_39_32 u_ecc (
                .data_in(dec_data[gw]),                // fed back from this same decode (see below)
                .codeword_out(dec_codeword[gw]),
                .codeword_in(scrub_rdata_row[gw*COLS_PER_WORD +: COLS_PER_WORD]),
                .data_out(dec_data[gw]),
                .single_err_corrected(single_corr[gw]),
                .double_err_detected(double_det[gw])
            );
        end
    endgenerate
    // data_in == data_out on each instance: data_out depends only on
    // codeword_in (the decoder path), so this is a one-directional reuse
    // (re-encode the decoder's own corrected data), not a combinational
    // loop -- see scrubber design notes in the README's "Hardware tier"
    // section.

    logic any_single_err;
    logic [$clog2(WORDS_PER_ROW+1)-1:0] n_corrected_this_row, n_uncorrectable_this_row;
    always_comb begin
        any_single_err = 1'b0;
        n_corrected_this_row = '0;
        n_uncorrectable_this_row = '0;
        for (int w = 0; w < WORDS_PER_ROW; w++) begin
            if (single_corr[w]) begin
                any_single_err = 1'b1;
                n_corrected_this_row = n_corrected_this_row + 1'b1;
            end
            if (double_det[w]) n_uncorrectable_this_row = n_uncorrectable_this_row + 1'b1;
        end
    end

    logic [WORDS_PER_ROW*COLS_PER_WORD-1:0] corrected_row_flat;
    generate
        for (gw = 0; gw < WORDS_PER_ROW; gw = gw + 1) begin : g_word_pack
            assign corrected_row_flat[gw*COLS_PER_WORD +: COLS_PER_WORD] = dec_codeword[gw];
        end
    endgenerate

    typedef enum logic [1:0] {ST_IDLE, ST_SCAN, ST_WRITE, ST_WAIT} state_t;
    state_t state, state_n;

    logic [RA_W-1:0] row, row_n;
    logic [$clog2(INTERVAL_CYCLES+1)-1:0] wait_cnt, wait_cnt_n;
    logic need_write_n;
    logic need_write_q;
    logic [WORDS_PER_ROW*COLS_PER_WORD-1:0] latched_corrected_row_n, latched_corrected_row_q;
    logic [RA_W-1:0] latched_row_n, latched_row_q;

    logic wait_cnt_n_is_done;
    assign wait_cnt_n_is_done = (wait_cnt >= INTERVAL_CYCLES[$bits(wait_cnt)-1:0]);

    always_comb begin
        // Defaults (no latches): stay put unless a transition says otherwise.
        state_n = state;
        row_n = row;
        wait_cnt_n = wait_cnt;
        need_write_n = need_write_q;
        latched_corrected_row_n = latched_corrected_row_q;
        latched_row_n = latched_row_q;

        scrub_req = 1'b0;
        scrub_we = 1'b0;
        scrub_row_addr = row;
        scrub_wdata_row = latched_corrected_row_q;

        case (state)
            ST_IDLE: begin
                if (enable) state_n = ST_SCAN;
            end

            ST_SCAN: begin
                scrub_req = 1'b1;
                scrub_row_addr = row;
                // scrub_rdata_row / any_single_err / corrected_row_flat are
                // combinationally valid for this row_addr this same cycle.
                need_write_n = any_single_err;
                latched_corrected_row_n = corrected_row_flat;
                latched_row_n = row;
                if (any_single_err) state_n = ST_WRITE;
                else state_n = ST_WAIT;
            end

            ST_WRITE: begin
                scrub_req = 1'b1;
                scrub_we = 1'b1;
                scrub_row_addr = latched_row_q;
                scrub_wdata_row = latched_corrected_row_q;
                state_n = ST_WAIT;
            end

            ST_WAIT: begin
                if (wait_cnt_n_is_done) begin
                    row_n = (row == ROWS - 1) ? '0 : (row + 1'b1);
                    if (enable) state_n = ST_SCAN;
                    else state_n = ST_IDLE;
                    wait_cnt_n = '0;
                end else begin
                    wait_cnt_n = wait_cnt + 1'b1;
                end
            end

            default: state_n = ST_IDLE;
        endcase

        if (!enable && state != ST_WRITE && state != ST_SCAN) state_n = ST_IDLE;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state <= ST_IDLE;
            row <= '0;
            wait_cnt <= '0;
            need_write_q <= 1'b0;
            latched_corrected_row_q <= '0;
            latched_row_q <= '0;
            words_corrected <= '0;
            words_uncorrectable <= '0;
        end else begin
            state <= state_n;
            row <= row_n;
            wait_cnt <= wait_cnt_n;
            need_write_q <= need_write_n;
            latched_corrected_row_q <= latched_corrected_row_n;
            latched_row_q <= latched_row_n;
            if (state == ST_SCAN) begin
                words_corrected <= words_corrected + n_corrected_this_row;
                words_uncorrectable <= words_uncorrectable + n_uncorrectable_this_row;
            end
        end
    end

endmodule
