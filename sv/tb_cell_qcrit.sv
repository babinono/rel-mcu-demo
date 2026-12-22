// Sweeps injected charge on a single rnm_cell, previously written with
// data=1 (sensitive node starts HIGH), and records whether it upsets.
// Reads charges (fC, one per line) from sv/work/qcrit_sweep_input.txt
// (produced by scripts/compare_sv.py), writes "<charge_fC> <upset>" per
// line to sv/work/qcrit_sweep_results.txt.
`timescale 1ps/1fs

module tb_cell_qcrit;
    logic clk = 0;
    logic rst_n;
    logic we, wdata, inj_trig;
    real  inj_charge_fC;
    logic bit_out, upset;
    real  q, qb;

    always #5000 clk = ~clk; // 10ns clock period, irrelevant to node dynamics timing

    rnm_cell dut (
        .clk(clk), .rst_n(rst_n), .we(we), .wdata(wdata),
        .inj_trig(inj_trig), .inj_charge_fC(inj_charge_fC),
        .bit_out(bit_out), .upset(upset), .q(q), .qb(qb)
    );

    integer fin, fout, r;
    real charge;

    task write_one(input bit value);
        // Nonblocking, and set up a half clock period before the edge:
        // avoids the classic race where a testbench's own post-edge code
        // (we <= 0) could otherwise be scheduled before the DUT's own
        // posedge-triggered always block samples `we` on the same edge.
        @(negedge clk);
        we <= 1'b1; wdata <= value; inj_trig <= 1'b0; inj_charge_fC <= 0.0;
        @(posedge clk);
        we <= 1'b0;
        #200; // WRITE_SETTLE_PS margin
    endtask

    task inject(input real q_fC);
        inj_charge_fC = q_fC;
        inj_trig = 1'b1;
        #1;
        inj_trig = 1'b0;
        #4000; // > SETTLE_PS so the result is final before the next write
    endtask

    initial begin
        rst_n = 0; we = 0; wdata = 0; inj_trig = 0; inj_charge_fC = 0.0;
        #1 rst_n = 1;

        fin = $fopen("sv/work/qcrit_sweep_input.txt", "r");
        if (fin == 0) begin
            $display("ERROR: could not open sv/work/qcrit_sweep_input.txt");
            $finish;
        end
        fout = $fopen("sv/work/qcrit_sweep_results.txt", "w");

        while (!$feof(fin)) begin
            r = $fscanf(fin, "%f\n", charge);
            if (r != 1) continue;
            write_one(1'b1); // always start from a known '1' before each injection
            inject(charge);
            $fdisplay(fout, "%0.6f %0d", charge, upset);
        end

        $fclose(fin);
        $fclose(fout);
        $display("tb_cell_qcrit done");
        $finish;
    end
endmodule
