// Dumps sram_array_rnm.sv's actual generate-loop COL localparam for every
// (word, bit) at its default geometry (WORDS_PER_ROW=4, COLS_PER_WORD=39,
// INTERLEAVE=4), one "COL <word> <bit> <physical_col>" line per cell, via
// direct hierarchical reference into the elaborated instances -- not a
// re-derivation of the formula, but a read of what the real RTL actually
// computed. scripts/compare_sv.py's interleave_equivalence() compares this
// against mcu.interleave.InterleaveMap for the same parameters.
`timescale 1ps/1fs

module tb_interleave_dump;
    localparam int ROWS = 8, WPR = 4, CPW = 39;

    logic clk = 0, rst_n = 1, we = 0;
    logic [$clog2(ROWS)-1:0] row_addr = 0;
    logic [WPR*CPW-1:0] wdata_row = 0, rdata_row;
    logic inj_trig = 0;
    logic [$clog2(ROWS)-1:0] inj_row = 0;
    logic [$clog2(WPR*CPW)-1:0] inj_physical_col = 0;
    real inj_charge_fC = 0;

    sram_array_rnm #(
        .ROWS(ROWS), .WORDS_PER_ROW(WPR), .COLS_PER_WORD(CPW), .INTERLEAVE(4)
    ) dut (
        .clk(clk), .rst_n(rst_n), .we(we), .row_addr(row_addr),
        .wdata_row(wdata_row), .rdata_row(rdata_row),
        .inj_trig(inj_trig), .inj_row(inj_row),
        .inj_physical_col(inj_physical_col), .inj_charge_fC(inj_charge_fC)
    );

    genvar gw, gb;
    generate
        for (gw = 0; gw < WPR; gw = gw + 1) begin : dump_word
            for (gb = 0; gb < CPW; gb = gb + 1) begin : dump_bit
                initial $display("COL %0d %0d %0d", gw, gb, dut.g_row[0].g_word[gw].g_bit[gb].COL);
            end
        end
    endgenerate

    initial #1 $finish;
endmodule
