// Reads 39-bit received codewords (one binary string per line) from
// sv/work/ecc_test_vectors.txt (produced by scripts/compare_sv.py), decodes
// each one through ecc_hsiao_39_32, and writes "<single_err_corrected>
// <double_err_detected>" per line to sv/work/ecc_test_results.txt for the
// Python side to compare against mcu.ecc.decode()'s own decoder_says
// classification (clean / corrected / detected_uncorrectable).
`timescale 1ps/1fs

module tb_ecc_equiv;
    logic [38:0] codeword_in;
    logic [31:0] data_out;
    logic        single_err_corrected, double_err_detected;
    logic [31:0] data_in;
    logic [38:0] codeword_out;

    ecc_hsiao_39_32 dut (
        .data_in(data_in), .codeword_out(codeword_out),
        .codeword_in(codeword_in), .data_out(data_out),
        .single_err_corrected(single_err_corrected),
        .double_err_detected(double_err_detected)
    );

    integer fin, fout, r, code;

    initial begin
        data_in = '0;
        fin = $fopen("sv/work/ecc_test_vectors.txt", "r");
        if (fin == 0) begin
            $display("ERROR: could not open sv/work/ecc_test_vectors.txt");
            $finish;
        end
        fout = $fopen("sv/work/ecc_test_results.txt", "w");

        while (!$feof(fin)) begin
            r = $fscanf(fin, "%b\n", codeword_in);
            if (r != 1) continue;
            #1; // let the combinational decoder settle
            $fdisplay(fout, "%0d %0d", single_err_corrected, double_err_detected);
        end

        $fclose(fin);
        $fclose(fout);
        $display("tb_ecc_equiv done");
        $finish;
    end
endmodule
