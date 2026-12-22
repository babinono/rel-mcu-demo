// Top-level macro testbench: writes random data to every word, replays
// strike events from sv/work/events.txt (produced by
// scripts/export_events_for_sv.py against the SAME attention-head
// pipeline as the rest of this repo), interleaving normal reads/writes
// and scrubber passes with the strikes. At the end, reads every word, logs
// per-word ECC outcomes and per-cell upsets to sv/work/macro_results.txt,
// and dumps a VCD of q/qb for the single most-hit cell (localparams from
// sv/event_params.svh).
`timescale 1ps/1fs

module tb_macro;
    localparam int ROWS = 8, WPR = 4, CPW = 39, INTERLEAVE = 4;
    localparam int ADDR_W = $clog2(ROWS * WPR);
    localparam int COLS = WPR * CPW;

    logic clk = 0, rst_n;
    logic we;
    logic [ADDR_W-1:0] addr;
    logic [31:0] wdata, rdata;
    logic err_corrected, err_uncorrectable;
    logic scrub_enable;
    logic [15:0] words_corrected, words_uncorrectable;
    logic scrub_req_out;
    logic inj_trig;
    logic [$clog2(ROWS)-1:0] inj_row;
    logic [$clog2(COLS)-1:0] inj_physical_col;
    real inj_charge_fC;

    always #5000 clk = ~clk; // 10 ns period

    sram_macro_top #(
        .ROWS(ROWS), .WORDS_PER_ROW(WPR), .COLS_PER_WORD(CPW),
        .INTERLEAVE(INTERLEAVE), .SCRUB_INTERVAL_CYCLES(8)
    ) dut (
        .clk(clk), .rst_n(rst_n), .we(we), .addr(addr), .wdata(wdata), .rdata(rdata),
        .err_corrected(err_corrected), .err_uncorrectable(err_uncorrectable),
        .scrub_enable(scrub_enable), .words_corrected(words_corrected),
        .words_uncorrectable(words_uncorrectable), .scrub_req_out(scrub_req_out),
        .inj_trig(inj_trig), .inj_row(inj_row), .inj_physical_col(inj_physical_col),
        .inj_charge_fC(inj_charge_fC)
    );

`include "event_params.svh"

    logic [31:0] golden_data [0:ROWS*WPR-1];

    task automatic ext_write(input logic [ADDR_W-1:0] a, input logic [31:0] d);
        while (scrub_req_out) @(posedge clk); // avoid the documented write/scrub race
        @(negedge clk);
        we <= 1'b1; addr <= a; wdata <= d;
        @(posedge clk);
        we <= 1'b0;
    endtask

    task automatic ext_read(
        input logic [ADDR_W-1:0] a,
        output logic [31:0] d, output logic ec, output logic eu
    );
        while (scrub_req_out) @(posedge clk);
        @(negedge clk);
        we <= 1'b0; addr <= a;
        @(posedge clk);
        #1; // let the combinational array-read + ECC-decode path settle
        d = rdata; ec = err_corrected; eu = err_uncorrectable;
    endtask

    // Same physical-column formula as sram_array_rnm.sv's generate loop,
    // used here only to log (row, col) for upset_arr entries.
    function automatic int physical_col(input int w, input int b);
        int chunk, offset, chunk_base;
        chunk = w / INTERLEAVE;
        offset = w % INTERLEAVE;
        chunk_base = chunk * INTERLEAVE * CPW;
        physical_col = chunk_base + b * INTERLEAVE + offset;
    endfunction

    integer fevents, fresults, r, n_read;
    integer ev_row, ev_col;
    real ev_charge, ev_time, now_ps;
    string line;
    integer i, rr, ww, bb;
    logic [31:0] rd_tmp;
    logic ec_tmp, eu_tmp;

    initial begin
        rst_n = 1'b0; we = 1'b0; addr = '0; wdata = '0; scrub_enable = 1'b0;
        inj_trig = 1'b0; inj_row = '0; inj_physical_col = '0; inj_charge_fC = 0.0;
        #1 rst_n = 1'b1;

        // 1. Write random data to every word.
        for (i = 0; i < ROWS * WPR; i = i + 1) begin
            golden_data[i] = $random;
            ext_write(i[ADDR_W-1:0], golden_data[i]);
        end
        $display("tb_macro: wrote %0d words", ROWS * WPR);

        // 2. Enable the scrubber, then replay strike events, interleaving a
        // normal read between strikes.
        scrub_enable = 1'b1;

        fevents = $fopen("sv/work/events.txt", "r");
        if (fevents == 0) begin
            $display("ERROR: sv/work/events.txt not found -- run scripts/export_events_for_sv.py first");
            $finish;
        end
        now_ps = 0.0;
        while (!$feof(fevents)) begin
            n_read = $fgets(line, fevents);
            if (n_read == 0) continue;
            if (line[0] == "#") continue;
            r = $sscanf(line, "%d %d %f %f", ev_row, ev_col, ev_charge, ev_time);
            if (r != 4) continue;

            if (ev_time > now_ps) begin
                #(ev_time - now_ps);
                now_ps = ev_time;
            end

            inj_row = ev_row[$bits(inj_row)-1:0];
            inj_physical_col = ev_col[$bits(inj_physical_col)-1:0];
            inj_charge_fC = ev_charge;
            inj_trig = 1'b1; #1; inj_trig = 1'b0;

            ext_read($urandom_range(0, ROWS * WPR - 1), rd_tmp, ec_tmp, eu_tmp);
        end
        $fclose(fevents);

        #10000; // let the last event's settle window and trailing scrub passes finish

        // 3. Final verification pass: pause the scrubber for a clean, race-free read of every word.
        scrub_enable = 1'b0;
        repeat (4) @(posedge clk);

        fresults = $fopen("sv/work/macro_results.txt", "w");
        for (i = 0; i < ROWS * WPR; i = i + 1) begin
            ext_read(i[ADDR_W-1:0], rd_tmp, ec_tmp, eu_tmp);
            if (eu_tmp) $fdisplay(fresults, "WORD %0d UNCORRECTABLE", i);
            else if (ec_tmp) $fdisplay(fresults, "WORD %0d CORRECTED", i);
            else if (rd_tmp !== golden_data[i]) $fdisplay(fresults, "WORD %0d SILENT_MISCOMPARE", i);
            else $fdisplay(fresults, "WORD %0d CLEAN", i);
        end

        // Per-cell upsets (hierarchical reference into the array's internal
        // upset_arr, which tracks every physical cell independently of the
        // word-level ECC view above).
        for (rr = 0; rr < ROWS; rr = rr + 1) begin
            for (ww = 0; ww < WPR; ww = ww + 1) begin
                for (bb = 0; bb < CPW; bb = bb + 1) begin
                    if (dut.u_array.upset_arr[rr][ww][bb]) begin
                        $fdisplay(fresults, "UPSET %0d %0d", rr, physical_col(ww, bb));
                    end
                end
            end
        end

        $fdisplay(fresults, "SCRUB words_corrected %0d", words_corrected);
        $fdisplay(fresults, "SCRUB words_uncorrectable %0d", words_uncorrectable);
        $fclose(fresults);

        $display("tb_macro done. words_corrected=%0d words_uncorrectable=%0d",
                  words_corrected, words_uncorrectable);
        $finish;
    end

    initial begin
        $dumpfile("sv/work/most_hit_cell.vcd");
        $dumpvars(0,
            dut.u_array.g_row[MOST_HIT_ROW].g_word[MOST_HIT_WORD].g_bit[MOST_HIT_BIT].u_cell.q,
            dut.u_array.g_row[MOST_HIT_ROW].g_word[MOST_HIT_WORD].g_bit[MOST_HIT_BIT].u_cell.qb
        );
    end
endmodule
