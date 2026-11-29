// CNN feature-extraction accelerator.
// The top level only connects modules; all logic lives in the submodules.
//
//   DATAPATH      Path 1 read : dram_read_capture, kernel_storage,
//                               image_row_buffer
//                 Path 2 compute: image_column_window, convolution_array,
//                               post_processing
//                 Path 3 write  : output_staging_buffer,
//                               dram_write_serializer
//   CONTROL UNIT  main_phase_controller, dram_command_scheduler,
//                 control_status_counters, compute_sequencer
//
// Flow: DRAM -> dram_read_capture -> kernel_storage / image_row_buffer
//       -> image_column_window -> convolution_array -> post_processing
//       -> output_staging_buffer -> dram_write_serializer -> DRAM

module dut #(
  parameter int DRAM_ADDRESS_WIDTH = 32,
  parameter int DRAM_DQ_WIDTH = 8
)(
  // Clock and reset
  input  wire clk,
  input  wire reset_n,
  // Handshake
  input  wire start,
  output logic ready,
  // Unified DRAM
  output logic [1:0] CMD,
  output logic [DRAM_ADDRESS_WIDTH-1:0] addr,
  input  wire [DRAM_DQ_WIDTH-1:0] dout,
  output logic [DRAM_DQ_WIDTH-1:0] din,
  output logic oe
);

  // Implement the feature-extraction controller and datapath here.
  // 
 //--------------------------------------------------------------------------
  // Path 1 datapath signals
  //--------------------------------------------------------------------------
  logic [31:0]  read_pack_write_data;
  logic [5:0]   read_pack_destination_address;
  logic         image_row_buffer_write_enable;
  logic         kernel_weight_write_enable;
  logic [127:0] kernel_weight_bus;
  logic [31:0]  image_row_buffer_read_data;

  //--------------------------------------------------------------------------
  // Path 2 datapath signals
  //--------------------------------------------------------------------------
  logic [199:0] patch_pixel_bus;
  logic signed [19:0] convolution_result_top_left;
  logic signed [19:0] convolution_result_top_right;
  logic signed [19:0] convolution_result_bottom_left;
  logic signed [19:0] convolution_result_bottom_right;
  logic [11:0]  convolution_result_tag;
  logic [7:0]   output_pixel_byte;
  logic [11:0]  output_pixel_tag;

  //--------------------------------------------------------------------------
  // Path 3 datapath signals
  //--------------------------------------------------------------------------
  logic [31:0]  output_staging_read_data;

  //--------------------------------------------------------------------------
  // Control signals
  //--------------------------------------------------------------------------
  // main_phase_controller
  logic         run_start_pulse;
  logic         phase_load_kernels;
  logic         phase_stream;
  logic         phase_drain;
  // dram_command_scheduler
  logic [6:0]   read_burst_issue_tag;
  logic         all_kernel_reads_issued;
  logic         all_image_reads_issued;
  logic         all_writes_issued;
  logic         output_staging_read_enable;
  logic [5:0]   output_staging_read_address;
  logic         serializer_load_lower_enable;
  logic         serializer_load_upper_enable;
  logic         serializer_shift_enable;
  logic         dram_output_enable_next;
  logic         staging_half_drained_pulse;
  logic         staging_half_drained_index;
  // control_status_counters
  logic [5:0]   kernel_rows_received;
  logic         all_kernel_rows_received;
  logic [5:0]   image_rows_received;
  logic [3:0]   pooled_rows_finished;
  logic [1:0]   staging_half_full;
  // compute_sequencer
  logic         pooled_row_done_pulse;
  logic [2:0]   kernel_weight_read_kernel_index;
  logic         image_row_buffer_read_enable;
  logic [4:0]   window_fill_image_row_index;
  logic [2:0]   window_fill_word_index;
  logic [1:0]   window_position_source_select;
  logic [4:0]   window_low_half_enable;
  logic [4:0]   window_high_half_enable;
  logic [4:0]   window_refill_load_enable;
  logic [11:0]  pipeline_tag;

  //==========================================================================
  // DATAPATH · Path 1 (read)
  //==========================================================================
  dram_read_capture dram_read_capture_instance (
    .clk                           (clk),
    .reset_n                       (reset_n),
    .dout                          (dout),
    .read_burst_issue_tag          (read_burst_issue_tag),
    .read_pack_write_data          (read_pack_write_data),
    .read_pack_destination_address (read_pack_destination_address),
    .image_row_buffer_write_enable (image_row_buffer_write_enable),
    .kernel_weight_write_enable    (kernel_weight_write_enable)
  );

  kernel_storage kernel_storage_instance (
    .clk                             (clk),
    .read_pack_write_data            (read_pack_write_data),
    .read_pack_destination_address   (read_pack_destination_address),
    .kernel_weight_write_enable      (kernel_weight_write_enable),
    .kernel_weight_read_kernel_index (kernel_weight_read_kernel_index),
    .kernel_weight_bus               (kernel_weight_bus)
  );

  image_row_buffer image_row_buffer_instance (
    .clk                           (clk),
    .image_row_buffer_write_enable (image_row_buffer_write_enable),
    .read_pack_destination_address (read_pack_destination_address),
    .read_pack_write_data          (read_pack_write_data),
    .image_row_buffer_read_enable  (image_row_buffer_read_enable),
    .window_fill_image_row_index   (window_fill_image_row_index),
    .window_fill_word_index        (window_fill_word_index),
    .image_row_buffer_read_data    (image_row_buffer_read_data)
  );

  //==========================================================================
  // DATAPATH · Path 2 (compute)
  //==========================================================================
  image_column_window image_column_window_instance (
    .clk                           (clk),
    .image_row_buffer_read_data    (image_row_buffer_read_data),
    .window_position_source_select (window_position_source_select),
    .window_low_half_enable        (window_low_half_enable),
    .window_high_half_enable       (window_high_half_enable),
    .window_refill_load_enable     (window_refill_load_enable),
    .patch_pixel_bus               (patch_pixel_bus)
  );

  convolution_array convolution_array_instance (
    .clk                             (clk),
    .reset_n                         (reset_n),
    .patch_pixel_bus                 (patch_pixel_bus),
    .kernel_weight_bus               (kernel_weight_bus),
    .pipeline_tag                    (pipeline_tag),
    .convolution_result_top_left     (convolution_result_top_left),
    .convolution_result_top_right    (convolution_result_top_right),
    .convolution_result_bottom_left  (convolution_result_bottom_left),
    .convolution_result_bottom_right (convolution_result_bottom_right),
    .convolution_result_tag          (convolution_result_tag)
  );

  post_processing post_processing_instance (
    .clk                             (clk),
    .reset_n                         (reset_n),
    .convolution_result_top_left     (convolution_result_top_left),
    .convolution_result_top_right    (convolution_result_top_right),
    .convolution_result_bottom_left  (convolution_result_bottom_left),
    .convolution_result_bottom_right (convolution_result_bottom_right),
    .convolution_result_tag          (convolution_result_tag),
    .output_pixel_byte               (output_pixel_byte),
    .output_pixel_tag                (output_pixel_tag)
  );

  //==========================================================================
  // DATAPATH · Path 3 (write)
  //==========================================================================
  output_staging_buffer output_staging_buffer_instance (
    .clk                         (clk),
    .reset_n                     (reset_n),
    .output_pixel_byte           (output_pixel_byte),
    .output_pixel_tag            (output_pixel_tag),
    .output_staging_read_enable  (output_staging_read_enable),
    .output_staging_read_address (output_staging_read_address),
    .output_staging_read_data    (output_staging_read_data)
  );

  dram_write_serializer dram_write_serializer_instance (
    .clk                          (clk),
    .reset_n                      (reset_n),
    .output_staging_read_data     (output_staging_read_data),
    .serializer_load_lower_enable (serializer_load_lower_enable),
    .serializer_load_upper_enable (serializer_load_upper_enable),
    .serializer_shift_enable      (serializer_shift_enable),
    .dram_output_enable_next      (dram_output_enable_next),
    .din                          (din),
    .oe                           (oe)
  );

  //==========================================================================
  // CONTROL UNIT
  //==========================================================================
  main_phase_controller main_phase_controller_instance (
    .clk                     (clk),
    .reset_n                 (reset_n),
    .start                   (start),
    .ready                   (ready),
    .all_kernel_reads_issued (all_kernel_reads_issued),
    .all_image_reads_issued  (all_image_reads_issued),
    .all_writes_issued       (all_writes_issued),
    .run_start_pulse         (run_start_pulse),
    .phase_load_kernels      (phase_load_kernels),
    .phase_stream            (phase_stream),
    .phase_drain             (phase_drain)
  );

  dram_command_scheduler dram_command_scheduler_instance (
    .clk                          (clk),
    .reset_n                      (reset_n),
    .run_start_pulse              (run_start_pulse),
    .phase_load_kernels           (phase_load_kernels),
    .phase_stream                 (phase_stream),
    .phase_drain                  (phase_drain),
    .pooled_rows_finished         (pooled_rows_finished),
    .staging_half_full            (staging_half_full),
    .CMD                          (CMD),
    .addr                         (addr),
    .read_burst_issue_tag         (read_burst_issue_tag),
    .output_staging_read_enable   (output_staging_read_enable),
    .output_staging_read_address  (output_staging_read_address),
    .serializer_load_lower_enable (serializer_load_lower_enable),
    .serializer_load_upper_enable (serializer_load_upper_enable),
    .serializer_shift_enable      (serializer_shift_enable),
    .dram_output_enable_next      (dram_output_enable_next),
    .staging_half_drained_pulse   (staging_half_drained_pulse),
    .staging_half_drained_index   (staging_half_drained_index),
    .all_kernel_reads_issued      (all_kernel_reads_issued),
    .all_image_reads_issued       (all_image_reads_issued),
    .all_writes_issued            (all_writes_issued)
  );

  control_status_counters control_status_counters_instance (
    .clk                           (clk),
    .reset_n                       (reset_n),
    .run_start_pulse               (run_start_pulse),
    .kernel_weight_write_enable    (kernel_weight_write_enable),
    .image_row_buffer_write_enable (image_row_buffer_write_enable),
    .output_pixel_tag              (output_pixel_tag),
    .pooled_row_done_pulse         (pooled_row_done_pulse),
    .staging_half_drained_pulse    (staging_half_drained_pulse),
    .staging_half_drained_index    (staging_half_drained_index),
    .kernel_rows_received          (kernel_rows_received),
    .all_kernel_rows_received      (all_kernel_rows_received),
    .image_rows_received           (image_rows_received),
    .pooled_rows_finished          (pooled_rows_finished),
    .staging_half_full             (staging_half_full)
  );

  compute_sequencer compute_sequencer_instance (
    .clk                             (clk),
    .reset_n                         (reset_n),
    .run_start_pulse                 (run_start_pulse),
    .all_kernel_rows_received        (all_kernel_rows_received),
    .image_rows_received             (image_rows_received),
    .staging_half_full               (staging_half_full),
    .image_row_buffer_read_enable    (image_row_buffer_read_enable),
    .window_fill_image_row_index     (window_fill_image_row_index),
    .window_fill_word_index          (window_fill_word_index),
    .window_position_source_select   (window_position_source_select),
    .window_low_half_enable          (window_low_half_enable),
    .window_high_half_enable         (window_high_half_enable),
    .window_refill_load_enable       (window_refill_load_enable),
    .kernel_weight_read_kernel_index (kernel_weight_read_kernel_index),
    .pipeline_tag                    (pipeline_tag),
    .pooled_row_done_pulse           (pooled_row_done_pulse)
  );
endmodule



//**************************** DRAM READ CAPTURE ***********************************************
// *********************************************************************************************
// Captures one byte per cucle from the DRAM bus, packs every 4 bytes
// into a 32-bit word, and hands that word to image_row_buffer or kernel_storage
// together with its destination address. 
//*************************************************************************************************
// Timing (confirmed against the golden design):
//   T       dram_command_scheduler issues READ and drives read_burst_issue_tag
//   T + 6   DRAM drives D7 on dout; the tag leaves the delay pipeline
//   T + 7   D7 is in dram_read_data_register (beat 0)
//   T + 10  beat 3: first 4 bytes complete
//   T + 11  first word presented with its address and write enable
//   T + 14  beat 7: last 4 bytes complete
//   T + 15  second word presented
//
// read_burst_issue_tag = {tag_valid, tag_destination_is_kernel,
//                         tag_destination_index[4:0]}
//   image READ, row i, word w  : {1, 0, {i[2:0], w[1:0]}}
//   kernel READ, word j (0-15) : {1, 1, {1'b0, j[3:0]}}
//
// read_pack_destination_address = {tag_destination_index, ~read_beat_counter[2]}
//   image  : {row_slot[2:0], word_in_row[2:0]}          image_row_sram address
//   kernel : {1'b0, kernel_index[2:0], kernel_row[1:0]} kernel register index
// ************************************************************************************************
module dram_read_capture #(
  parameter int READ_TAG_DELAY_STAGES = 6
)(
  // Clock and reset
  input wire      clk,
  input wire      reset_n,
  // DRAM bus
  input wire [7:0]  dout, 
  // From dram_command_scheduler (Control Unit)
  input wire [6:0]  read_burst_issue_tag,
  // To image_row_buffer and kernel storage
  output logic [31:0] read_pack_write_data,
  output logic [5:0]  read_pack_destination_address,
  output logic        image_row_buffer_write_enable,
  output logic        kernel_weight_write_enable
);

// --------------- Internal Signals ------------------
logic [7:0]  dram_read_data_register;
logic [6:0]  read_burst_tag_delay_pipeline [0:READ_TAG_DELAY_STAGES-1];
logic [6:0]  delayed_read_burst_tag;
logic        read_burst_start;
logic [6:0]  active_burst_tag_register;
logic        tag_destination_is_kernel;
logic [4:0]  tag_destination_index;
logic        read_burst_active_register;
logic [2:0]  read_beat_counter;
logic [31:0] read_pack_register;
logic        read_pack_word_complete;
logic [5:0]  read_pack_destination_register;
logic        image_row_buffer_write_enable_register;
logic        kernel_weight_write_enable_register;

// Registered DRAM input: captures dout every cycle
always_ff @(posedge clk) begin
  dram_read_data_register <= dout; 
end

// Tag delay pipeline: a tag issued in cycle T is in the last stage 
// during cycle T + READ_TAG_DELAY_STAGES
always_ff @(posedge clk) begin
  if(!reset_n) begin
    for (int stage = 0; stage < READ_TAG_DELAY_STAGES; stage++)
        read_burst_tag_delay_pipeline[stage] <= 7'd0;
  end else begin
    read_burst_tag_delay_pipeline[0] <= read_burst_issue_tag;
    for (int stage = 1; stage < READ_TAG_DELAY_STAGES; stage++)
        read_burst_tag_delay_pipeline[stage] <= read_burst_tag_delay_pipeline[stage-1];
  end
end

assign delayed_read_burst_tag = read_burst_tag_delay_pipeline[READ_TAG_DELAY_STAGES-1];
assign read_burst_start       = delayed_read_burst_tag[6]; // valid bit 

// Active burst tag: held for all 8 beats of the burst
always_ff @(posedge clk) begin
  if(!reset_n)
    active_burst_tag_register <= 7'd0;
  else if (read_burst_start)
    active_burst_tag_register <= delayed_read_burst_tag; 
end

assign tag_destination_is_kernel = active_burst_tag_register[5];
assign tag_destination_index     = active_burst_tag_register[4:0]; 

// Burst active flag: set by a new burst, cleared after beat 7.
// A burst starting on beat 7 (back-to-back READs) keeps it set. 
always_ff @(posedge clk) begin
  if (!reset_n)
    read_burst_active_register <= 1'b0;
  else if (read_burst_start)
    read_burst_active_register <= 1'b1; 
  else if (read_burst_active_register && (read_beat_counter == 3'd7))
    read_burst_active_register <= 1'b0; 
end

// Beat counter: 0..7 within a burst
always_ff @(posedge clk) begin
  if (!reset_n)
    read_beat_counter <= 3'd0;
  else if (read_burst_start)
    read_beat_counter <= 3'd0;
  else if (read_burst_active_register)
    read_beat_counter <= read_beat_counter + 3'd1;
end

// Pack register: each byte shifts in from the right, so after 4 beats
// the first byte recieved (highest column) is in bits [31:24]
always_ff @ (posedge clk) begin
  if (read_burst_active_register)
    read_pack_register <= {read_pack_register[23:0], dram_read_data_register}; 
end

// 4th byte of a word shifts in this cycle (beat 3 and 7)
assign read_pack_word_complete = read_burst_active_register && (read_beat_counter[1:0] == 2'd3);


// Output Registers: address and write enable line up with the completed word 
// in the cycle after read_pack_word_complete
always_ff @(posedge clk) begin
  if (read_pack_word_complete)
    read_pack_destination_register <= {tag_destination_index, ~read_beat_counter[2]};
end

always_ff @(posedge clk) begin
  if(!reset_n) begin
    image_row_buffer_write_enable_register <= 1'b0;
    kernel_weight_write_enable_register <= 1'b0;
  end else begin
    image_row_buffer_write_enable_register <= read_pack_word_complete && !tag_destination_is_kernel;
    kernel_weight_write_enable_register    <= read_pack_word_complete && tag_destination_is_kernel; 
  end
end

// Output wiring
assign read_pack_write_data          = read_pack_register;
assign read_pack_destination_address = read_pack_destination_register;
assign image_row_buffer_write_enable = image_row_buffer_write_enable_register;
assign kernel_weight_write_enable    = kernel_weight_write_enable_register;

endmodule


//******************KERNEL STORAGE*****************************************************
//*************************************************************************************
// Holds all 8 kernels. (8 Kernels X 4 rows x 32bits) = 1024 flip-flops. 
// Delivers the 16 weights of one kernel every cycle

// Writing:
// (LOAD_KERNELS phase) - 32 WRITES from dram_read_capture:
//   kernel_weight_register[{kernel_index, kernel_row}] <= read_pack_write_data
//   when kernel_weight_write_enable = 1, where
//   read_pack_destination_address[4:0] = {kernel_index[2:0], kernel_row[1:0]}
//   Inside a row register, byte lane n is kernel column n.
//
// Read (every compute cycle):
//   compute_sequencer drives kernel_weight_read_kernel_index = k one cycle
//   before kernel k is used; kernel_weight_output_register presents it on
//   kernel_weight_bus the next cycle.
//   kernel_weight_bus[(4*m + n)*8 +: 8] = weight at kernel row m, column n
//**************************************************************************************
module kernel_storage (
  // Clock
  input wire    clk,
  // From dram_read_capture
  input wire [31:0] read_pack_write_data,
  input wire [5:0]  read_pack_destination_address,
  input wire        kernel_weight_write_enable,
  // From compute_sequencer 
  input wire [2:0]  kernel_weight_read_kernel_index,
  // To Convolution Array
  output logic [127:0] kernel_weight_bus
);

//-------------Internal Signals-------------------------------------
// index = {kernel_index[2:0], kernel_row[1:0]}
logic [31:0]  kernel_weight_register [0:31];
logic [4:0]   kernel_weight_write_index;
logic [31:0]  selected_kernel_row_0;
logic [31:0]  selected_kernel_row_1;
logic [31:0]  selected_kernel_row_2;
logic [31:0]  selected_kernel_row_3;
logic [127:0] kernel_weight_output_register;

assign kernel_weight_write_index = read_pack_destination_address[4:0];

// Write Path from dram_read_capture: decoder + enable, one 32-bit row register per write 
always_ff @ (posedge clk) begin
  if(kernel_weight_write_enable)
    kernel_weight_register[kernel_weight_write_index] <= read_pack_write_data; 
end 

// Read Path from compute_sequencer: four 8:1 miltiplexers, one per kernel row
assign selected_kernel_row_0 = kernel_weight_register[{kernel_weight_read_kernel_index, 2'd0}];
assign selected_kernel_row_1 = kernel_weight_register[{kernel_weight_read_kernel_index, 2'd1}];
assign selected_kernel_row_2 = kernel_weight_register[{kernel_weight_read_kernel_index, 2'd2}];
assign selected_kernel_row_3 = kernel_weight_register[{kernel_weight_read_kernel_index, 2'd3}];

// Output register (pipeline stage S0): {row 3, row 2, row 1, row 0}
always_ff @(posedge clk) begin
  kernel_weight_output_register <= {selected_kernel_row_3, selected_kernel_row_2,
                                    selected_kernel_row_1, selected_kernel_row_0};
end 

assign kernel_weight_bus = kernel_weight_output_register; 
endmodule 



//************************************IMAGE ROW BUFFER*********************************************************
//*************************************************************************************************************
// Wrapper around one sram_64x32 holding 8 image rows. 
//   8 row slots x 8 words x 4 pixels; row_slot = image row mod 8
//   address = {row_slot[2:0], word_in_row[2:0]}
//   word_in_row w holds image columns 4w ... 4w+3, lowest column in [7:0]
//
// Write port 0: packed words from dram_read_capture (address already formed).
// Read port 1 : compute_sequencer gives the image row and word; the row's low
//               3 bits are the slot, so no modulo logic is needed.
//
// Read timing (compute_sequencer drives the read controls in cycle X):
//   end of X     SRAM latches read enable, row index and word index
//   cycle X + 1  dout1 valid after the falling edge (+ model DELAY)
//   end of X + 1 image_row_buffer_read_data_register captures dout1
//   cycle X + 2  image_row_buffer_read_data valid for image_column_window
//***************************************************************************************************************
module image_row_buffer (
  // Clock
  input wire   clk,
  // Write port, from dram_read_capture 
  input wire        image_row_buffer_write_enable,
  input wire [5:0]  read_pack_destination_address,
  input wire [31:0] read_pack_write_data,
  // Read Port, from compute_sequencer (control unit)
  input wire        image_row_buffer_read_enable,
  input wire [4:0]  window_fill_image_row_index,
  input wire [2:0]  window_fill_word_index,
  // To image_column_window
  output logic [31:0] image_row_buffer_read_data
); 

// Internal Signals 
logic        image_row_sram_write_chip_select_active_low;
logic        image_row_sram_read_chip_select_active_low;
logic [5:0]  image_row_buffer_read_address;
logic [31:0] image_row_sram_read_data;
logic [31:0] image_row_buffer_read_data_register;

// Chip Selects (active low) and {row_slow, word_in_row}
assign image_row_sram_write_chip_select_active_low = ~image_row_buffer_write_enable;
assign image_row_sram_read_chip_select_active_low  = ~image_row_buffer_read_enable;
assign image_row_buffer_read_address = {window_fill_image_row_index[2:0], window_fill_word_index};

// SRAM port 0 writes to it, port 1 reads from it, both on clk
sram_64x32_1r1w image_row_sram(
  .clk0     (clk),
  .csb0     (image_row_sram_write_chip_select_active_low),
  .addr0    (read_pack_destination_address),
  .din0     (read_pack_write_data),
  .clk1     (clk),
  .csb1     (image_row_sram_read_chip_select_active_low),
  .addr1    (image_row_buffer_read_address),
  .dout1    (image_row_sram_read_data)
); 

// Read Data Register: captures dout1 every cycle, no logic in between
always_ff @(posedge clk) begin
  image_row_buffer_read_data_register <= image_row_sram_read_data; 
end 

// Outputs 
assign image_row_buffer_read_data = image_row_buffer_read_data_register; 
endmodule 

// 
//****************************************IMAGE COLUMN WINDOW**************************************
//*************************************************************************************************
// Five rows of 8-bit pixel registers. Postions 0-4 of every row form the 5x5 patch that convolutional_array reads. 
// Postions 5-7 hold the next columns. EACH row also has its own 32-bit refill register for the next 4 columns. 
//
// Storage per window row j (0 ... 4):
//   window_pixel_row_register[j][8*p +: 8]  = pixel at position p (0 ... 7)
//   window_refill_register[j][8*n +: 8]     = refill lane n (0 ... 3)
//   image_row_buffer_read_data[8*n +: 8]    = image column 4*word + n
//
// window_position_source_select (from compute_sequencer):
//   0  SHIFT              positions 0-5 <- positions 2-7
//                         positions 6-7 <- refill lanes 2-3 (don't care)
//   1  SHIFT_WITH_REFILL  positions 0-3 <- positions 2-5
//                         positions 4-7 <- refill lanes 0-3
//   2  LOAD               positions 0-3 <- read data lanes 0-3 (low half)
//                         positions 4-7 <- read data lanes 0-3 (high half)
//
// Enables, one bit per window row:
//   window_low_half_enable[j]     updates positions 0-3 of row j
//   window_high_half_enable[j]    updates positions 4-7 of row j
//   window_refill_load_enable[j]  window_refill_register[j] <- read data
//   SHIFT / SHIFT_WITH_REFILL: compute_sequencer sets both half enables of
//   all five rows. LOAD: one half of one row per read (priming).
//
// Schedule for one pooled row (driven by compute_sequencer):
//   priming (10 reads)        row j: word 0 -> low half, word 1 -> high half
//                             positions 0-7 = image columns 0-7
//   during even tile 2c       5 refill reads of word c + 2   (c = 0 ... 5)
//   after even tile           SHIFT
//   after odd tile 2c + 1     SHIFT_WITH_REFILL -> columns 4c + 4 ... 4c + 11
//   tile t (0 ... 14)         patch = image columns 2t ... 2t + 4
//   At tile 14, column 32 does not exist: position 4 holds a leftover value
//   and the convolution outputs that use it are masked in post_processing.
//
// patch_pixel_bus[(5*row + column)*8 +: 8] = patch pixel (row, column)
module image_column_window (
  // Clock
  input wire            clk, 
  // From image_row_buffer
  input wire [31:0]     image_row_buffer_read_data, 
  // From compute_sequencer (control_unit)
  input wire [1:0]      window_position_source_select,
  input wire [4:0]      window_low_half_enable, 
  input wire [4:0]      window_high_half_enable, 
  input wire [4:0]      window_refill_load_enable,
  // To convolution_array
  output logic [199:0]  patch_pixel_bus // 5x5x8 -> 200 bits 
); 

// Source select encoding 
localparam logic [1:0] WINDOW_SOURCE_SHIFT              = 2'd0; 
localparam logic [1:0] WINDOW_SOURCE_SHIFT_WITH_REFILL  = 2'd1;
localparam logic [1:0] WINDOW_SOURCE_LOAD               = 2'd2;

// ------------- Internal Signals -----------------
logic [63:0] window_pixel_row_register [0:4];   // 8 positions x 8 bits
logic [31:0] window_refill_register    [0:4];   // 4 lanes x 8 bits

genvar window_row;
genvar patch_column;

generate
  for (window_row = 0; window_row < 5; window_row++) begin : window_row_slice
    // Next-value candidates for this row (positions 0-7)
    logic [63:0] shift_row_value;
    logic [63:0] shift_with_refill_row_value;
    logic [63:0] load_row_value;
    logic [63:0] next_row_value;

    assign shift_row_value = {window_refill_register[window_row][31:16],
                                window_pixel_row_register[window_row][63:16]};

    assign shift_with_refill_row_value = {window_refill_register[window_row],
                                          window_pixel_row_register[window_row][47:16]};

    assign load_row_value = {image_row_buffer_read_data, image_row_buffer_read_data};

    assign next_row_value =
      (window_position_source_select == WINDOW_SOURCE_LOAD)              ? load_row_value :
      (window_position_source_select == WINDOW_SOURCE_SHIFT_WITH_REFILL) ? shift_with_refill_row_value :
                                                                            shift_row_value;
    // Pixel registers: low half = positions 0-3, high half = positions 4-7
    always_ff @ (posedge clk) begin
      if(window_low_half_enable[window_row])
        window_pixel_row_register[window_row][31:0] <= next_row_value[31:0];
      if(window_high_half_enable[window_row])
        window_pixel_row_register[window_row][63:32] <= next_row_value[63:32];
    end 

    // Refill Register: next 4 image columns of this row 
    always_ff @(posedge clk) begin
      if (window_refill_load_enable[window_row])
        window_refill_register[window_row] <= image_row_buffer_read_data; 
    end

    // Outputs: positions 0-4 of this row form one patch row 
    for (patch_column = 0; patch_column < 5; patch_column++) begin : patch_column_slice
      assign patch_pixel_bus[(5*window_row + patch_column)*8 +: 8] =
        window_pixel_row_register[window_row][8*patch_column +: 8];
    end
  end 
endgenerate
endmodule 

// *********************************************CONVOLUTION UNIT************************************************
// One 4x4 dot product: 16 signed 8-bit pixels x 16 signed 8 bit weights. 
// Two pipeline stages; result appears 2 cycles after its inputs.
//
//   S1  16 multipliers (16-bit products)
//       adder level 1: 8 sums (17-bit)
//       adder level 2: 4 sums (18-bit) -> convolution_partial_sum_register
//   S2  adder level 3: 2 sums (19-bit)
//       adder level 4: 1 sum  (20-bit) -> convolution_result_register
//
// Each adder level grows by one bit, so nothing can overflow:
//   worst case 16 x (-128 x -128) = 262,144 = 2^18 fits in 20-bit signed.
//
// Bus layout (index i = 4*kernel_row + kernel_column, 0 ... 15):
//   window_pixel_slice[8*i +: 8]   pixel under weight i
//   kernel_weight_bus[8*i +: 8]    weight i
//****************************************************************************************************************
module convolution_unit (
  // Clock
  input wire          clk, 
  // From convolution_array (wiring slice of patch_pixel_bus)
  input wire [127:0]  window_pixel_slice,
  // From kernel_storage
  input wire [127:0]  kernel_weight_bus, 
  // To post_processing 
  output logic signed [19:0] convolution_result 
); 

// ------------- Internal Signals --------------
logic [255:0] product_bus;                         // 16 x 16-bit products
logic [135:0] adder_level_1_bus;                   //  8 x 17-bit sums
logic [71:0]  adder_level_2_bus;                   //  4 x 18-bit sums
logic [71:0]  convolution_partial_sum_register;    //  S1 pipeline register
logic [37:0]  adder_level_3_bus;                   //  2 x 19-bit sums
logic signed [19:0] adder_level_4_sum;             //  1 x 20-bit sum
logic signed [19:0] convolution_result_register;   //  S2 pipeline register



genvar lane; 

generate 
  // Stage 1: multipliers 
  for (lane = 0; lane < 16; lane++) begin: multiply_lane
    assign product_bus[16*lane +: 16] = 
      $signed(window_pixel_slice[8*lane +: 8]) * $signed(kernel_weight_bus[8*lane +: 8]);
  end 

  // Stage 1: adder level 1 (16->8), sign-extended by one bit 
  for (lane = 0; lane < 8; lane++) begin : adder_level_1_lane
    assign adder_level_1_bus[17*lane +: 17] =
      $signed({product_bus[16*(2*lane)   + 15], product_bus[16*(2*lane)   +: 16]}) +
      $signed({product_bus[16*(2*lane+1) + 15], product_bus[16*(2*lane+1) +: 16]});
  end

  // Stage 1: adder level 2 (8->4) 
  for (lane = 0; lane < 4; lane++) begin : adder_level_2_lane
    assign adder_level_2_bus[18*lane +: 18] =
      $signed({adder_level_1_bus[17*(2*lane)   + 16], adder_level_1_bus[17*(2*lane)   +: 17]}) +
      $signed({adder_level_1_bus[17*(2*lane+1) + 16], adder_level_1_bus[17*(2*lane+1) +: 17]});
  end

  // Stage S2: adder level 3 (4->2)
  for (lane = 0; lane < 2; lane++) begin : adder_level_3_lane
    assign adder_level_3_bus[19*lane +: 19] =
      $signed({convolution_partial_sum_register[18*(2*lane)   + 17], convolution_partial_sum_register[18*(2*lane)   +: 18]}) +
      $signed({convolution_partial_sum_register[18*(2*lane+1) + 17], convolution_partial_sum_register[18*(2*lane+1) +: 18]});
  end
endgenerate 

// Stage S2 adder level 4 (2->1)
assign adder_level_4_sum = $signed({adder_level_3_bus[18], adder_level_3_bus[18:0]}) +
                             $signed({adder_level_3_bus[37], adder_level_3_bus[37:19]});

// Pipeline registers 
always_ff @(posedge clk) begin
  convolution_partial_sum_register <= adder_level_2_bus;     // S1
  convolution_result_register      <= adder_level_4_sum;     // S2
end

// Outputs 
assign convolution_result = convolution_result_register; 
endmodule 

//*************************************** CONVOLUTION ARRAY *****************************************************************
// **************************************************************************************************************************
// Four convolution_unit instances share the 16 weights of kernel k and each
// read a different 4x4 slice of the 5x5 patch, so one cycle produces the
// whole 2x2 block of convolution outputs that pools into one output pixel.
//
//   Instance                       Patch rows  Patch columns  Output
//   convolution_unit_top_left        0-3         0-3          C(2r,     2c)
//   convolution_unit_top_right       0-3         1-4          C(2r,     2c + 1)
//   convolution_unit_bottom_left     1-4         0-3          C(2r + 1, 2c)
//   convolution_unit_bottom_right    1-4         1-4          C(2r + 1, 2c + 1)
//
// patch_pixel_bus[(5*row + column)*8 +: 8]  from image_column_window
// pipeline_tag = {valid, kernel_index[2:0], tile_column[3:0], pooled_row[3:0]}
//   enters with the patch and weights (stage S0) and leaves with the results
//   2 cycles later (convolution_tag_stage_1/2_register).
//****************************************************************************************************************************

module convolution_array (
  // Clock and reset 
  input wire                clk, 
  input wire                reset_n, 
  // From image_column_window and kernel_storage (Stage S0)
  input wire [199:0]        patch_pixel_bus, 
  input wire [127:0]        kernel_weight_bus,
  // From computer_sequencer (control unit)
  input wire [11:0]         pipeline_tag,
  // To post_processing (Stage S2)
  output logic signed [19:0]  convolution_result_top_left,
  output logic signed [19:0]  convolution_result_top_right,
  output logic signed [19:0]  convolution_result_bottom_left,
  output logic signed [19:0]  convolution_result_bottom_right,
  output logic        [11:0]  convolution_result_tag
);

// ----------------- Internal Signals -----------------------------
logic [127:0] window_pixel_slice_top_left;
logic [127:0] window_pixel_slice_top_right;
logic [127:0] window_pixel_slice_bottom_left;
logic [127:0] window_pixel_slice_bottom_right;
logic [11:0]  convolution_tag_stage_1_register;
logic [11:0]  convolution_tag_stage_2_register;


genvar kernel_row; 
genvar kernel_column; 


// Patch Slices: weight (m,n) meets patch pixel (m + row_offset, n+column_offset)
generate 
  for (kernel_row = 0; kernel_row < 4; kernel_row++) begin : slice_row
    for (kernel_column = 0; kernel_column < 4; kernel_column++) begin : slice_column
      assign window_pixel_slice_top_left    [8*(4*kernel_row + kernel_column) +: 8] =
              patch_pixel_bus[8*(5*(kernel_row    ) + kernel_column    ) +: 8];
      assign window_pixel_slice_top_right   [8*(4*kernel_row + kernel_column) +: 8] =
              patch_pixel_bus[8*(5*(kernel_row    ) + kernel_column + 1) +: 8];
      assign window_pixel_slice_bottom_left [8*(4*kernel_row + kernel_column) +: 8] =
              patch_pixel_bus[8*(5*(kernel_row + 1) + kernel_column    ) +: 8];
       assign window_pixel_slice_bottom_right[8*(4*kernel_row + kernel_column) +: 8] =
              patch_pixel_bus[8*(5*(kernel_row + 1) + kernel_column + 1) +: 8];
    end
  end
endgenerate

// Convolution Units 
convolution_unit convolution_unit_top_left (
  .clk                (clk),
  .window_pixel_slice (window_pixel_slice_top_left),
  .kernel_weight_bus  (kernel_weight_bus),
  .convolution_result (convolution_result_top_left)
);

convolution_unit convolution_unit_top_right (
  .clk                (clk),
  .window_pixel_slice (window_pixel_slice_top_right),
  .kernel_weight_bus  (kernel_weight_bus),
  .convolution_result (convolution_result_top_right)
);

convolution_unit convolution_unit_bottom_left (
  .clk                (clk),
  .window_pixel_slice (window_pixel_slice_bottom_left),
  .kernel_weight_bus  (kernel_weight_bus),
  .convolution_result (convolution_result_bottom_left)
);

convolution_unit convolution_unit_bottom_right (
  .clk                (clk),
  .window_pixel_slice (window_pixel_slice_bottom_right),
  .kernel_weight_bus  (kernel_weight_bus),
  .convolution_result (convolution_result_bottom_right)
);

// Tag Pipeline: tavels alongside data through S1 and S2 
always_ff @(posedge clk) begin
  if (!reset_n) begin
    convolution_tag_stage_1_register <= 12'd0;
    convolution_tag_stage_2_register <= 12'd0;
  end else begin
    convolution_tag_stage_1_register <= pipeline_tag;
    convolution_tag_stage_2_register <= convolution_tag_stage_1_register;
  end
end

// Outputs 
assign convolution_result_tag = convolution_tag_stage_2_register; 
endmodule 


//******************************************** POST PROCESSING *****************************************
//******************************************************************************************************
// Turns the four convolution results of one 2x2 block into one finished
// output byte, in two pipeline stages.
//
//   S3  Leaky ReLU on each result:  x > 0 -> x,  else (x + 3) >>> 2
//       zero extension (masking):   tile_column = 14 -> right column = 0
//                                   pooled_row  = 14 -> bottom row   = 0
//       pool sum of the four activations       -> pool_sum_register (22-bit)
//   S4  divide by 4 toward zero:    S > 0 -> S >>> 2, else (S + 3) >>> 2
//       clip to signed byte [-128, 127]
//       + 128 (flip bit 7)                     -> output_pixel_register
//
// Why masking: the convolution output is 29 x 29 (columns and rows 0 ... 28).
// Zero extension adds column 29 and row 29 so it pools evenly to 15 x 15.
// Tile 14 / pooled row 14 is the only block that touches column / row 29.
//
// Widths: convolution result 20, activation 20, pool sum 22, quotient 20.
//
// Tag = {valid, kernel_index[2:0], tile_column[3:0], pooled_row[3:0]}
//   convolution_result_tag (S2) -> post_tag_stage_3_register ->
//   post_tag_stage_4_register = output_pixel_tag (with output_pixel_byte)

module post_processing (
  // Clock and reset 
  input wire          clk,
  input wire          reset_n, 
  // From convolution_array (Stage S2)
  input  wire signed [19:0] convolution_result_top_left,
  input  wire signed [19:0] convolution_result_top_right,
  input  wire signed [19:0] convolution_result_bottom_left,
  input  wire signed [19:0] convolution_result_bottom_right,
  input  wire        [11:0] convolution_result_tag,
  // To output_staging_buffer (Stage S4)
  output logic [7:0]        output_pixel_byte,
  output logic [11:0]       output_pixel_tag
); 

// ----------------------------- Internal Signals -----------------------------------------------

logic        [3:0]  result_tile_column;
logic        [3:0]  result_pooled_row;
logic               mask_right_column;
logic               mask_bottom_row;
logic signed [19:0] activation_top_left;
logic signed [19:0] activation_top_right;
logic signed [19:0] activation_bottom_left;
logic signed [19:0] activation_bottom_right;
logic signed [19:0] masked_activation_top_right;
logic signed [19:0] masked_activation_bottom_left;
logic signed [19:0] masked_activation_bottom_right;
logic signed [21:0] pool_sum;
logic signed [21:0] pool_sum_register;
logic        [11:0] post_tag_stage_3_register;
// Stage S4
logic signed [21:0] pool_quotient;
logic               quotient_above_maximum;
logic               quotient_below_minimum;
logic        [7:0]  clipped_pixel;
logic        [7:0]  output_pixel_register;
logic        [11:0] post_tag_stage_4_register;

// Stage 3: Leaky ReLU
assign activation_top_left     = (convolution_result_top_left     > 20'sd0) ? convolution_result_top_left
                                : ((convolution_result_top_left     + 20'sd3) >>> 2);
assign activation_top_right    = (convolution_result_top_right    > 20'sd0) ? convolution_result_top_right
                                : ((convolution_result_top_right    + 20'sd3) >>> 2);
assign activation_bottom_left  = (convolution_result_bottom_left  > 20'sd0) ? convolution_result_bottom_left
                                : ((convolution_result_bottom_left  + 20'sd3) >>> 2);
assign activation_bottom_right = (convolution_result_bottom_right > 20'sd0) ? convolution_result_bottom_right
                                : ((convolution_result_bottom_right + 20'sd3) >>> 2);

// Stage 3: Zero extension (column 29 and row 29 do not exist)
assign result_tile_column = convolution_result_tag[7:4];
assign result_pooled_row  = convolution_result_tag[3:0];
assign mask_right_column  = (result_tile_column == 4'd14);
assign mask_bottom_row    = (result_pooled_row  == 4'd14);

assign masked_activation_top_right    = mask_right_column                     ? 20'sd0 : activation_top_right;
assign masked_activation_bottom_left  = mask_bottom_row                       ? 20'sd0 : activation_bottom_left;
assign masked_activation_bottom_right = (mask_right_column || mask_bottom_row) ? 20'sd0 : activation_bottom_right;

// Stage 3: 2x2 Pool sum (operands sign-extend to 22 bits)
assign pool_sum = activation_top_left + masked_activation_top_right + masked_activation_bottom_left + masked_activation_bottom_right;

// Stage 4: divide by 4 towards 0, clip, +128 unbiasing 
assign pool_quotient = (pool_sum_register > 22'sd0) ? (pool_sum_register >>> 2)
                       : ((pool_sum_register + 22'sd3) >>> 2);

assign quotient_above_maximum = (pool_quotient > 22'sd127);
assign quotient_below_minimum = (pool_quotient < -22'sd128);

assign clipped_pixel = quotient_above_maximum ? 8'h7F :
                        quotient_below_minimum ? 8'h80 :
                                                pool_quotient[7:0];
// Pipeline registers 
always_ff @(posedge clk) begin 
  pool_sum_register <= pool_sum;                                        // S3 
  output_pixel_register <= {~clipped_pixel[7], clipped_pixel[6:0]};     // S4: + 128
end 

always_ff @(posedge clk) begin
  if(!reset_n) begin
    post_tag_stage_3_register <= 12'd0;
    post_tag_stage_4_register <= 12'd0;
  end else begin
    post_tag_stage_3_register <= convolution_result_tag;
    post_tag_stage_4_register <= post_tag_stage_3_register;
  end
end 

// Outputs
assign output_pixel_byte = output_pixel_register; 
assign output_pixel_tag = post_tag_stage_4_register; 
endmodule 

//************************************ OUTPUT STAGING BUFFER ******************************************************
//*****************************************************************************************************************
// Reorders output bytes for DRAM. Compute produces bytes kernel-innermost. 
// (k = 0 ... 7 for column c, then column c + 1); DRAM wants each map's
// pooled row as 16 contiguous bytes. This buffer packs 4 bytes per map into
// a 32-bit word and stores whole pooled rows in a ping-pong SRAM.
//
// Pack registers (flip-flops), one per map k = 0 ... 7:
//   output_pack_register[k][8*lane +: 8], lane = c mod 4 (lanes 0-2 only;
//   the lane-3 byte goes straight into the SRAM word with lanes 0-2)
//
// SRAM word write (one cycle after the byte arrives):
//   c mod 4 = 3   word = {byte, lane 2, lane 1, lane 0}     (c = 3, 7, 11)
//   c = 14        word = {8'h00 pad, byte, lane 1, lane 0}  (group 3)
//   address = {pooled_row[0], kernel_index[2:0], c[3:2]}
//
// SRAM map: 64 words = 2 halves x 8 maps x 4 groups
//   output_staging_address = {staging_half, map, group}
//   staging_half = pooled_row[0]: compute fills one half while the
//   dram_command_scheduler drains the other
//   group g holds output columns 4g ... 4g + 3, lowest column in [7:0]
//
// Read port (from dram_command_scheduler, for dram_write_serializer):
//   cycle X       output_staging_read_enable and address driven
//   end of X      SRAM latches them
//   end of X + 1  output_staging_read_data_register captures dout1
//   cycle X + 2   output_staging_read_data valid
//
// output_pixel_tag = {valid, kernel_index[2:0], tile_column[3:0], pooled_row[3:0]}
module output_staging_buffer(
  // Clock and reset
  input wire clk, 
  input wire reset_n, 
  // From post_processing 
  input wire [7:0]  output_pixel_byte, 
  input wire [11:0] output_pixel_tag,
  // Read port, from dram_command_scheduler (control unit)
  input wire       output_staging_read_enable,
  input wire [5:0] output_staging_read_address,
  // To dram_write_serialzier 
  output logic [31:0] output_staging_read_data
);

//---------------- Internal Signals -------------------------

// Tag fields
  logic        output_pixel_valid;
  logic [2:0]  output_pixel_kernel_index;
  logic [3:0]  output_pixel_tile_column;
  logic [3:0]  output_pixel_pooled_row;
  logic [1:0]  output_pixel_lane;
  logic        output_pixel_is_last_column;
  logic        output_staging_word_complete;
// Pack registers and word assembly
  logic [23:0] output_pack_register [0:7];
  logic [23:0] selected_pack_register;
  logic [31:0] output_staging_word;
// SRAM write port registers
  logic        output_staging_write_pending_register;
  logic [5:0]  output_staging_write_address_register;
  logic [31:0] output_staging_write_data_register;
// SRAM read port
  logic        output_staging_write_chip_select_active_low;
  logic        output_staging_read_chip_select_active_low;
  logic [31:0] output_staging_sram_read_data;
  logic [31:0] output_staging_read_data_register;



genvar map;

//--------------------------------------------------------------------------
// Tag fields
//--------------------------------------------------------------------------
assign output_pixel_valid          = output_pixel_tag[11];
assign output_pixel_kernel_index   = output_pixel_tag[10:8];
assign output_pixel_tile_column    = output_pixel_tag[7:4];
assign output_pixel_pooled_row     = output_pixel_tag[3:0];
assign output_pixel_lane           = output_pixel_tile_column[1:0];
assign output_pixel_is_last_column = (output_pixel_tile_column == 4'd14);

// the 4th byte of a group (or the last real byte, c = 14) is arriving
assign output_staging_word_complete = output_pixel_valid &&
                                      ((output_pixel_lane == 2'd3) || output_pixel_is_last_column);



// Pack registers: byte for map k, lane c mod 4 (lanes 0-2)
generate
  for (map = 0; map < 8; map++) begin : pack_register_map
    always_ff @(posedge clk) begin
        if (output_pixel_valid && (output_pixel_kernel_index == map)) begin
        if (output_pixel_lane == 2'd0) output_pack_register[map][7:0]   <= output_pixel_byte;
        if (output_pixel_lane == 2'd1) output_pack_register[map][15:8]  <= output_pixel_byte;
        if (output_pixel_lane == 2'd2) output_pack_register[map][23:16] <= output_pixel_byte;
      end
    end
  end
endgenerate

// Word assembly: lanes 0-2 form the pack register, plus arriving byte.
assign selected_pack_register = output_pack_register[output_pixel_kernel_index];

assign output_staging_word = output_pixel_is_last_column
                            ? {8'h00, output_pixel_byte, selected_pack_register[15:0]}   // pad lane = 0
                            : {output_pixel_byte, selected_pack_register};

//SRAM Write Port Registers: word is written the cycle after its last byte arrives
always_ff @(posedge clk) begin 
  if(!reset_n)
    output_staging_write_pending_register <= 1'b0; 
  else 
    output_staging_write_pending_register <= output_staging_word_complete; 
end 

always_ff @(posedge clk) begin
  if (output_staging_word_complete) begin
    output_staging_write_address_register <= {output_pixel_pooled_row[0], output_pixel_kernel_index, output_pixel_tile_column[3:2]};
    output_staging_write_data_register    <= output_staging_word;
  end 
end 

// Chip Selects
assign output_staging_write_chip_select_active_low = ~output_staging_write_pending_register;
assign output_staging_read_chip_select_active_low  = ~output_staging_read_enable;

// SRAM: port 0 writes, port 1 reads, both on clk
sram_64x32_1r1w output_staging_sram (
  .clk0  (clk),
  .csb0  (output_staging_write_chip_select_active_low),
  .addr0 (output_staging_write_address_register),
  .din0  (output_staging_write_data_register),
  .clk1  (clk),
  .csb1  (output_staging_read_chip_select_active_low),
  .addr1 (output_staging_read_address),
  .dout1 (output_staging_sram_read_data)
);

// Read Data Register 
always_ff @(posedge clk) begin
  output_staging_read_data_register <= output_staging_sram_read_data; 
end 

// Output 
assign output_staging_read_data = output_staging_read_data_register; 
endmodule 


//************************************************************** DRAM WRITE SERIALIZER *************************************************************
//**************************************************************************************************************************************************
// Turns two 32-bit staging words into one 8-byte DRAM WRITE burst, sent
// MSB first (byte offset 7 = D7 first) one byte per cycle on din, with oe.
//
// One WRITE burst = map k, pooled row r, half h (output columns 8h ... 8h+7):
//   dram_write_word_upper_register = staging group 2h + 1
//                                    (columns 8h + 7 ... 8h + 4 = D7 ... D4)
//   dram_write_word_lower_register = staging group 2h
//                                    (columns 8h + 3 ... 8h     = D3 ... D0)
//   din = dram_write_word_upper_register[31:24]
//   Each shift moves both registers up one byte; the top byte of the lower
//   register enters the bottom of the upper register.
//
// Timing (all controls from dram_command_scheduler's write pipeline;
// WRITE command on the DRAM pins in cycle T):
//   T + 1         staging read of group 2h     (lower word)
//   T + 2         staging read of group 2h + 1 (upper word)
//   T + 3         lower word on output_staging_read_data
//                 serializer_load_lower_enable -> lower register
//   T + 4         upper word on output_staging_read_data
//                 serializer_load_upper_enable -> upper register
//                 dram_output_enable_next = 1
//   T + 5         din = D7, oe = 1
//   T + 5 ... 11  serializer_shift_enable: both registers shift one byte
//   T + 6 ... 12  din = D6 ... D0, oe = 1
//   (dram_output_enable_next is 1 in T + 4 ... T + 11, so oe is 1 in
//    T + 5 ... T + 12)
//
// Back-to-back WRITEs (next WRITE at T + 8): after 4 shifts the lower
// register is empty, so the next burst's lower load in T + 11 may land while
// the upper register still sends this burst's last bytes (load beats shift).
// Its upper load in T + 12 lands as this burst's D0 leaves, so din and oe
// run without a gap.
//
// din and oe come straight from flip-flops (registered DRAM interface).
module dram_write_serializer (
  // Clock and reset
  input wire clk,
  input wire reset_n,
  // From output_staging_buffer
  input wire [31:0]   output_staging_read_data,
  // From dram_command_scheduler (control unit)
  input wire          serializer_load_upper_enable,
  input wire          serializer_load_lower_enable, 
  input wire          serializer_shift_enable, 
  input wire          dram_output_enable_next,
  // DRAM bus
  output logic [7:0]  din, 
  output logic        oe
);

// Internal Signals 
logic [31:0] dram_write_word_upper_register;    // D7 ... D4; [31:24] drives din
logic [31:0] dram_write_word_lower_register;    // D3 ... D0; feeds the upper register
logic        dram_output_enable_register;

// Lower Regiser: load (beats shift), else shift up on byte
always_ff @(posedge clk) begin
  if (!reset_n)
    dram_write_word_lower_register <= 32'd0; 
  else if (serializer_load_lower_enable)
    dram_write_word_lower_register <= output_staging_read_data; 
  else if (serializer_shift_enable)
    dram_write_word_lower_register <= {dram_write_word_lower_register[23:0], 8'h00};
end 

// Upper Register: load, else shfit up one byte taking the lower register's top byte
always_ff @(posedge clk) begin
  if (!reset_n)
    dram_write_word_upper_register <= 32'd0;
  else if (serializer_load_upper_enable)
    dram_write_word_upper_register <= output_staging_read_data;
  else if (serializer_shift_enable)
    dram_write_word_upper_register <= {dram_write_word_upper_register[23:0],
                                        dram_write_word_lower_register[31:24]};
end

// Output Enable Register 
always_ff @(posedge clk) begin
  if (!reset_n)
    dram_output_enable_register <= 1'b0;
  else
    dram_output_enable_register <= dram_output_enable_next;
end

// Outputs to DRAM Bus
assign din = dram_write_word_upper_register[31:24];
assign oe  = dram_output_enable_register;
endmodule



















































//=====================================================================================================================================================================
//================================================================CONTROL UNIT=========================================================================================


//================================================== main_phase_controller===========================================================================================
// Five-state phase FSM. Tells the other sequencers which trafic is allowed and raises ready only after last output byte is in DRAM

//   IDLE          ready = 1; waits for start
//   LOAD_KERNELS  scheduler issues kernel READs 0-15
//   STREAM        scheduler issues image READs and output WRITEs; compute runs
//   DRAIN         all image READs issued; output WRITEs only
//   FINISH        wait FINISH_WAIT_CYCLES for the last WRITE's final beat
//
// Transitions
//   IDLE         -> LOAD_KERNELS  start
//   LOAD_KERNELS -> STREAM        all_kernel_reads_issued
//   STREAM       -> DRAIN         all_image_reads_issued
//   DRAIN        -> FINISH        all_writes_issued
//   FINISH       -> IDLE          finish_counter reaches FINISH_WAIT_CYCLES - 1
//
// run_start_pulse is high for the one cycle start is accepted in IDLE; every
// counter in the control unit clears on it, so back-to-back tests without a
// reset start from a clean state.

module main_phase_controller #(
  parameter int FINISH_WAIT_CYCLES = 13 
)(
  // Clock, reset, and handshake 
  input wire clk, 
  input wire reset_n,
  input wire start,
  output logic ready,
  // From dram_command_scheduler 
  input wire  all_kernel_reads_issued,
  input wire  all_image_reads_issued, 
  input wire  all_writes_issued,
  // To dram_command_scheduler, computer_sequencer, and control_status_registers 
  output logic run_start_pulse, 
  output logic phase_load_kernels, 
  output logic phase_stream, 
  output logic phase_drain
); 

// State Encoding
localparam logic [2:0] STATE_IDLE         = 3'd0;
localparam logic [2:0] STATE_LOAD_KERNELS = 3'd1;
localparam logic [2:0] STATE_STREAM       = 3'd2;
localparam logic [2:0] STATE_DRAIN        = 3'd3;
localparam logic [2:0] STATE_FINISH       = 3'd4;

// Internal Signals 
logic [2:0] main_phase_state_register;
logic [2:0] main_phase_state_next;
logic [3:0] finish_counter;
logic       ready_register;

// Next State Logic 
always_comb begin 
  main_phase_state_next = main_phase_state_register; 
  case (main_phase_state_register)
    STATE_IDLE : if (start)   main_phase_state_next = STATE_LOAD_KERNELS; 
    STATE_LOAD_KERNELS: if (all_kernel_reads_issued) main_phase_state_next = STATE_STREAM;
    STATE_STREAM:       if (all_image_reads_issued)  main_phase_state_next = STATE_DRAIN;
    STATE_DRAIN:        if (all_writes_issued)       main_phase_state_next = STATE_FINISH;
    STATE_FINISH:       if (finish_counter == 4'(FINISH_WAIT_CYCLES - 1))
                                                      main_phase_state_next = STATE_IDLE;
    default:                                          main_phase_state_next = STATE_IDLE;
  endcase 
end

// State Register 
always_ff @(posedge clk) begin 
  if (!reset_n)
    main_phase_state_register <= STATE_IDLE; 
  else 
    main_phase_state_register <= main_phase_state_next; 
end 

// Finish counter: counts cycles spent in FINISH
always_ff @(posedge clk) begin
  if (!reset_n || main_phase_state_register != STATE_FINISH)
    finish_counter <= 4'd0;
  else
    finish_counter <= finish_counter + 4'd1;
end

// Ready register: 1 whenever the next state is IDLE
always_ff @(posedge clk) begin
  if (!reset_n)
    ready_register <= 1'b1;
  else
    ready_register <= (main_phase_state_next == STATE_IDLE);
end

// Outputs
assign ready              = ready_register;
assign run_start_pulse    = (main_phase_state_register == STATE_IDLE) && start;
assign phase_load_kernels = (main_phase_state_register == STATE_LOAD_KERNELS);
assign phase_stream       = (main_phase_state_register == STATE_STREAM);
assign phase_drain        = (main_phase_state_register == STATE_DRAIN);
endmodule 



//==========================================dram_command_scheduler================================================================
// Owns the DRAM command bus. Every cycle it decides whether the next cycle carries a READ, WRITE, or nothing, 
// and registers CMD, addr,and the read tag. For every WRITE, it also runs the write pipeline that drives the staging-buffer reads and serializer. 
//
//  READ ORDER (Path 1)
//  -------------------
//    LOAD_KERNELS : kernel words j = 0 ... 15         addr = 8 * j
//    STREAM       : image words n = 0 ... 127         addr = 0x100 + 8 * n
//                   (n = 4 * image row + word, row = n[6:2], word = n[1:0])
//    Read gate (image READs only): image row <= 2 * pooled_rows_finished + 7,
//    so a row is only fetched once its image_row_sram slot is free.
//
//  WRITE ORDER (Path 3)
//  --------------------
//    write_pointer n = 0 ... 239 = {pooled row r = n[7:4], map k = n[3:1],
//                                   half h = n[0]}
//    addr = 0x600 + 240 * k + 16 * r + 8 * h    (output columns 8h ... 8h + 7)
//    Write gate: staging_half_full[r[0]] (pooled row r is complete in the
//    output_staging_buffer half r[0]).
//
//  DECISION (every cycle, for the command that appears on CMD next cycle)
//  ---------------------------------------------------------------------
//    1. a READ is a candidate          -> issue it once its spacing is met
//       (a waiting READ blocks WRITEs, so reads are never starved)
//    2. else a WRITE is a candidate    -> issue it once its spacing is met
//    3. else                           -> IDLE
//
//  COMMAND SPACING (cycles between commands, as seen on CMD)
//  --------------------------------------------------------
//    READ  after READ  >= 8      READ  after WRITE >= 7
//    WRITE after WRITE >= 8      WRITE after READ  >= 9
//    command_spacing_counter = cycles since the last command was decided
//    (0 in the cycle after), so a command may be decided this cycle when
//    counter >= spacing - 1.
//
//  WRITE PIPELINE (WRITE on CMD in cycle T; stage n is the WRITE of T + n)
//  -----------------------------------------------------------------------
//    write_command_tag_register (stage 0, in T) = {valid, half, map, h}
//    write_issue_delay_pipeline[n], n = 1 ... 11:
//      stage 1       output_staging_read_enable, address {half, map, h, 0}
//                    (staging group 2h, lower word)
//      stage 2       output_staging_read_enable, address {half, map, h, 1}
//                    (staging group 2h + 1, upper word)
//                    staging_half_drained_pulse if map = 7 and h = 1
//                    (the row's last staging read; the half is free after it)
//      stage 3       serializer_load_lower_enable
//      stage 4       serializer_load_upper_enable, dram_output_enable_next
//      stages 5-11   serializer_shift_enable,      dram_output_enable_next
//    -> din = D7 ... D0 with oe = 1 in T + 5 ... T + 12 (golden timing)
//    Two WRITEs 8 cycles apart are in the pipeline at the same time, which
//    is why it is a shift register and not one counter.
//
//  read_burst_issue_tag (valid in the same cycle as CMD = READ)
//    kernel word j : {1, 1, {1'b0, j[3:0]}}
//    image word n  : {1, 0, n[4:0]}  = {1, 0, {row[2:0], word[1:0]}}

module dram_command_scheduler (
  // Clock and reset
  input wire        clk,
  input wire        reset_n, 
  // From main_phase_controller 
  input wire        run_start_pulse,
  input wire        phase_load_kernels, 
  input wire        phase_stream, 
  input wire        phase_drain,
  // From control_status_counters 
  input wire [3:0]  pooled_rows_finished, 
  input wire [1:0]  staging_half_full,
  // DRAM command bus
  output logic [1:0]  CMD,
  output logic [31:0] addr,
  // To dram_read_capture 
  output logic [6:0] read_burst_issue_tag,
  // To output_staging_buffer (read port)
  output logic       output_staging_read_enable,
  output logic [5:0] output_staging_read_address,
  // To dram_wrtie_serializer
  output logic        serializer_load_lower_enable,
  output logic        serializer_load_upper_enable,
  output logic        serializer_shift_enable,
  output logic        dram_output_enable_next,
  // To control_status_counters
  output logic        staging_half_drained_pulse,
  output logic        staging_half_drained_index,
  // To main_phase_controller 
  output logic       all_kernel_reads_issued, 
  output logic       all_image_reads_issued,
  output logic       all_writes_issued
); 

// Constants 
localparam logic [1:0]  COMMAND_IDLE  = 2'd0;
localparam logic [1:0]  COMMAND_READ  = 2'd1;
localparam logic [1:0]  COMMAND_WRITE = 2'd2;
localparam logic [31:0] IMAGE_BASE_ADDRESS  = 32'h0000_0100;
localparam logic [31:0] OUTPUT_BASE_ADDRESS = 32'h0000_0600;
localparam logic [3:0]  SPACING_COUNTER_MAXIMUM = 4'd15;
localparam logic [7:0]  TOTAL_WRITES = 8'd240;
localparam int          WRITE_PIPELINE_STAGES = 11;

// -------------------  Internal Signals ---------------------------   
  // READ Pointers
  logic [4:0]  kernel_read_pointer;             // 0 ... 16
  logic [7:0]  image_read_pointer;              // 0 ... 128
  logic [4:0]  image_read_row;
  logic [5:0]  image_read_row_limit;            // 2 * pooled_rows_finished + 7
  // WRITE Pointers
  logic [7:0]  write_pointer;                   // 0 ... 240
  logic [3:0]  write_pooled_row;                // r
  logic [2:0]  write_map;                       // k
  logic        write_half;                      // h (output columns 8h ... 8h + 7)
  logic        write_staging_half;              // r[0]

  // Spacing
  logic [3:0]  command_spacing_counter;
  logic        last_command_was_write;
  logic        read_spacing_met;
  logic        write_spacing_met; 
  // Decision
  logic        kernel_read_candidate;
  logic        image_read_candidate;
  logic        read_candidate;
  logic        write_candidate;
  logic        issue_kernel_read;
  logic        issue_image_read;
  logic        issue_read;
  logic        issue_write;
  // Address and tag of each READ kind
  logic [31:0] kernel_read_address;
  logic [6:0]  kernel_read_burst_tag;
  logic [31:0] image_read_address;
  logic [6:0]  image_read_burst_tag;
  logic [31:0] output_map_offset;               // 240 * k
  logic [31:0] output_write_address;
  logic [5:0]  write_command_tag;               // {valid, half, map, h}

  // Next values for the registered outputs
  logic [31:0] next_command_address;
  logic [6:0]  next_read_burst_issue_tag;
  // Registered outputs
  logic [1:0]  command_register;
  logic [31:0] command_address_register;
  logic [6:0]  read_burst_issue_tag_register;
  logic [5:0]  write_command_tag_register;                              // stage 0
  logic [5:0]  write_issue_delay_pipeline [1:WRITE_PIPELINE_STAGES];    // stages 1 ... 11

// Read Gate: fetch image row only while it is within 8 rows of compute
assign image_read_row       =     image_read_pointer[6:2]; 
assign image_read_row_limit =     {1'b0, pooled_rows_finished, 1'b0} + 6'd7;

// Read Candidates 
assign all_kernel_reads_issued = kernel_read_pointer[4]; // pointer == 16
assign all_image_reads_issued  = image_read_pointer[7];  // pointer == 128

assign kernel_read_candidate = phase_load_kernels && !all_kernel_reads_issued; 
assign image_read_candidate  = phase_stream && !all_image_reads_issued && ({1'b0, image_read_row} <= image_read_row_limit); 

assign read_candidate = kernel_read_candidate || image_read_candidate; 

// Address and tag for each kind of READ 
assign kernel_read_address    = {24'd0, kernel_read_pointer[3:0], 3'b000};
assign kernel_read_burst_tag  = {1'b1, 1'b1, 1'b0, kernel_read_pointer[3:0]};
assign image_read_address     = IMAGE_BASE_ADDRESS + {21'd0, image_read_pointer[6:0], 3'b000};
assign image_read_burst_tag   = {1'b1, 1'b0, image_read_pointer[4:0]};

// Write Pointer Fields n = {r, k, h}
assign write_pooled_row   = write_pointer[7:4];
assign write_map          = write_pointer[3:1];
assign write_half         = write_pointer[0];
assign write_staging_half = write_pooled_row[0];
assign all_writes_issued  = (write_pointer == TOTAL_WRITES);

// Write Candidate: the pooled row is complete in its staging half
assign write_candidate = (phase_stream || phase_drain) && !all_writes_issued && staging_half_full[write_staging_half]; 

// Write Address: 
assign output_map_offset    = {21'd0, write_map, 8'h00} - {25'd0, write_map, 4'h0};
assign output_write_address = OUTPUT_BASE_ADDRESS + output_map_offset
                            + {24'd0, write_pooled_row, 4'h0} + {28'd0, write_half, 3'b000};

// Write tag that enteres the write pipeline withthe WRITE cmd
assign write_command_tag = {1'b1, write_staging_half, write_map, write_half};

//-----------Decision-------------

// Spacing Check
assign read_spacing_met  = last_command_was_write ? (command_spacing_counter >= 4'd6)    // W -> R >= 7
                                                    : (command_spacing_counter >= 4'd7);   // R -> R >= 8
assign write_spacing_met = last_command_was_write ? (command_spacing_counter >= 4'd7)    // W -> W >= 8
                                                    : (command_spacing_counter >= 4'd8);   // R -> W >= 9

// Priority: READ first, a WRITE only when no READ is waiting
assign issue_kernel_read = kernel_read_candidate && read_spacing_met;
assign issue_image_read  = image_read_candidate  && read_spacing_met;
assign issue_read        = issue_kernel_read || issue_image_read;
assign issue_write       = !read_candidate && write_candidate && write_spacing_met;

// Address and tag for the command decided this cycle 
always_comb begin
  if (issue_kernel_read) begin
    next_command_address = kernel_read_address; 
    next_read_burst_issue_tag = kernel_read_burst_tag; 
  end else if (issue_image_read) begin
    next_command_address = image_read_address; 
    next_read_burst_issue_tag = image_read_burst_tag; 
  end else if (issue_write) begin
    next_command_address      = output_write_address;
    next_read_burst_issue_tag = 7'd0;
  end else begin
    next_command_address      = command_address_register;
    next_read_burst_issue_tag = 7'd0;
  end
end 

//  Pointers Updated 
always_ff @(posedge clk) begin
  if (!reset_n || run_start_pulse) begin
    kernel_read_pointer <= 5'd0;
    image_read_pointer  <= 8'd0;
    write_pointer       <= 8'd0; 
  end else begin
    if (issue_kernel_read) kernel_read_pointer <= kernel_read_pointer + 5'd1;
    if (issue_image_read)  image_read_pointer  <= image_read_pointer  + 8'd1;
    if (issue_write)       write_pointer       <= write_pointer       + 8'd1;
  end
end

// Spacing Counter and last command type 
always_ff @(posedge clk) begin
  if (!reset_n || run_start_pulse) begin
    command_spacing_counter <= SPACING_COUNTER_MAXIMUM;
    last_command_was_write  <= 1'b0;
  end else if (issue_read || issue_write) begin
    command_spacing_counter <= 4'd0;
    last_command_was_write  <= issue_write;
  end else if (command_spacing_counter != SPACING_COUNTER_MAXIMUM) begin
    command_spacing_counter <= command_spacing_counter + 4'd1;
  end
end

// Registered DRAM command, address and read tag 
always_ff @(posedge clk) begin
  if (!reset_n) begin
    command_register              <= COMMAND_IDLE;
    command_address_register      <= 32'd0;
    read_burst_issue_tag_register <= 7'd0;
    write_command_tag_register    <= 6'd0; 
  end else begin
    command_register              <= issue_read  ? COMMAND_READ  : issue_write ? COMMAND_WRITE : COMMAND_IDLE;
    command_address_register      <= next_command_address;
    read_burst_issue_tag_register <= next_read_burst_issue_tag;
    write_command_tag_register    <= issue_write ? write_command_tag : 6'd0;
  end
end

// WRITE PIPELINE stage n holds the WRITE that was on CMD n cycles ago
 always_ff @(posedge clk) begin
  if (!reset_n) begin
    for (int stage = 1; stage <= WRITE_PIPELINE_STAGES; stage++)
      write_issue_delay_pipeline[stage] <= 6'd0;
  end else begin
    write_issue_delay_pipeline[1] <= write_command_tag_register;
    for (int stage = 2; stage <= WRITE_PIPELINE_STAGES; stage++)
      write_issue_delay_pipeline[stage] <= write_issue_delay_pipeline[stage-1];
  end
end

// Stage fileds: tag = {valid, half, map[2:0], h}
logic        write_stage_1_valid;
logic        write_stage_2_valid;
logic [5:0]  write_stage_1_lower_address;      // {half, map, h, 0} = group 2h
logic [5:0]  write_stage_2_upper_address;      // {half, map, h, 1} = group 2h + 1
logic        write_stage_2_last_of_row;        // map = 7 and h = 1

assign write_stage_1_valid         = write_issue_delay_pipeline[1][5];
assign write_stage_2_valid         = write_issue_delay_pipeline[2][5];
assign write_stage_1_lower_address = {write_issue_delay_pipeline[1][4:0], 1'b0};
assign write_stage_2_upper_address = {write_issue_delay_pipeline[2][4:0], 1'b1};
assign write_stage_2_last_of_row   = (write_issue_delay_pipeline[2][3:0] == 4'b1111);

//---------------------------- Outputs --------------------------
// DRAM command bus and read tag
assign CMD = command_register; 
assign addr = command_address_register; 
assign read_burst_issue_tag = read_burst_issue_tag_register; 

// Staging reads: stage 1 lower word, stage 2 upper word
// (stages 1 and 2 never hold valid WRITEs at the same time: WRITEs are at least 8 cycles apart)
assign output_staging_read_enable  = write_stage_1_valid || write_stage_2_valid;
assign output_staging_read_address = write_stage_1_valid ? write_stage_1_lower_address
                                                          : write_stage_2_upper_address;


// Serializer controls
assign serializer_load_lower_enable = write_issue_delay_pipeline[3][5];
assign serializer_load_upper_enable = write_issue_delay_pipeline[4][5];
assign serializer_shift_enable      = write_issue_delay_pipeline[5][5]  || write_issue_delay_pipeline[6][5]  ||
                                      write_issue_delay_pipeline[7][5]  || write_issue_delay_pipeline[8][5]  ||
                                      write_issue_delay_pipeline[9][5]  || write_issue_delay_pipeline[10][5] ||
                                      write_issue_delay_pipeline[11][5];
assign dram_output_enable_next      = serializer_load_upper_enable || serializer_shift_enable;

// Staging half drained: the row's last WRITE (map 7, h = 1) does the row's
// last staging read in stage 2; the half may be refilled after that cycle
assign staging_half_drained_pulse = write_stage_2_valid && write_stage_2_last_of_row;
assign staging_half_drained_index = write_issue_delay_pipeline[2][4];
endmodule 


//==============================================control_status_registers====================================== 
//
// Shared progress counters. Watches datapath strobes and counts what has
// actually happened, so the sequencers can check "has it arrived yet?"
//
//   kernel_rows_received   counts kernel_weight_write_enable    (0 ... 32)
//   image_rows_received    image_row_buffer_write_enable / 8    (0 ... 32)
//                          (8 SRAM words = one complete image row; rows
//                           arrive in order, so the count is the row number
//                           below which every row is stored)
//   pooled_rows_finished   counts pooled_row_done_pulse         (0 ... 15)
//                          from compute_sequencer
//   staging_half_full[h]   output_staging_buffer half h holds a complete
//                          pooled row that has not been written to DRAM yet
//     set   : output_pixel_tag = {valid, k = 7, c = 14, row r}, h = r[0]
//             (the last byte of pooled row r leaves post_processing; its
//              staging word is written the next cycle)
//     clear : staging_half_drained_pulse from dram_command_scheduler, for
//             half staging_half_drained_index (the row's last staging read)
//
// Who reads what
//   compute_sequencer      kernel / image counts, staging_half_full
//                          (row r may start only when half r[0] is empty)
//   dram_command_scheduler pooled_rows_finished (read gate),
//                          staging_half_full (write gate)
//
// All counters and flags clear on reset and on run_start_pulse.

module control_status_counters (
  // Clock and reset
  input wire          clk, 
  input wire          reset_n, 
  // From main_phase_controller 
  input wire          run_start_pulse, 
  // Observed datapath strobes (from dram_read_capture) 
  input wire          kernel_weight_write_enable, 
  input wire          image_row_buffer_write_enable, 
  // Observed datapath tag (from post_processing)
  input wire [11:0]   output_pixel_tag,
  // From computer_sequencer
  input wire          pooled_row_done_pulse, 
  // From dram_command_scheduler 
  input  wire        staging_half_drained_pulse,
  input  wire        staging_half_drained_index,
  // To the sequencers 
  output logic [5:0] kernel_rows_received, 
  output logic       all_kernel_rows_received, 
  output logic [5:0] image_rows_received, 
  output logic [3:0] pooled_rows_finished,
  output logic [1:0] staging_half_full
); 

// ---------------------- Internal Signals --------------------------------
logic [5:0] kernel_rows_received_counter;     // 0 ... 32
logic [8:0] image_words_received_counter;     // 0 ... 256 SRAM words
logic [3:0] pooled_rows_finished_counter;     // 0 ... 15
logic [1:0] staging_half_full_register;       // one flag per staging half
logic       pooled_row_last_byte;             // output_pixel_tag is {1, 7, 14, r}
logic       pooled_row_last_byte_half;        // r[0]
logic [1:0] staging_half_set;                 // row complete in half 0 / 1
logic [1:0] staging_half_clear;               // half 0 / 1 written out

// Counters 
always_ff @(posedge clk) begin
  if (!reset_n || run_start_pulse) begin
    kernel_rows_received_counter <= 6'd0;
    image_words_received_counter <= 9'd0;
    pooled_rows_finished_counter <= 4'd0;
  end else begin
    if (kernel_weight_write_enable)
      kernel_rows_received_counter <= kernel_rows_received_counter + 6'd1;
    if (image_row_buffer_write_enable)
      image_words_received_counter <= image_words_received_counter + 9'd1;
    if (pooled_row_done_pulse)
      pooled_rows_finished_counter <= pooled_rows_finished_counter + 4'd1;
  end
end

// Staging half flags
// last byte of a pooled row: valid, kernel 7, tile column 14
assign pooled_row_last_byte      = output_pixel_tag[11] && (output_pixel_tag[10:8] == 3'd7) &&
                                     (output_pixel_tag[7:4] == 4'd14);
assign pooled_row_last_byte_half = output_pixel_tag[0];

// one set and one clear strobe per half (index 0 / 1)
assign staging_half_set[0]   = pooled_row_last_byte       && !pooled_row_last_byte_half;
assign staging_half_set[1]   = pooled_row_last_byte       &&  pooled_row_last_byte_half;
assign staging_half_clear[0] = staging_half_drained_pulse && !staging_half_drained_index;
assign staging_half_clear[1] = staging_half_drained_pulse &&  staging_half_drained_index;

// half 0: set when its row completes, cleared when it is written out
always_ff @(posedge clk) begin
  if (!reset_n || run_start_pulse)
    staging_half_full_register[0] <= 1'b0;
  else if (staging_half_set[0])
    staging_half_full_register[0] <= 1'b1;
  else if (staging_half_clear[0])
    staging_half_full_register[0] <= 1'b0;
end

// half 1: same as half 0
always_ff @(posedge clk) begin
  if (!reset_n || run_start_pulse)
    staging_half_full_register[1] <= 1'b0;
  else if (staging_half_set[1])
    staging_half_full_register[1] <= 1'b1;
  else if (staging_half_clear[1])
    staging_half_full_register[1] <= 1'b0;
end

// Outputs 
assign kernel_rows_received = kernel_rows_received_counter; 
assign all_kernel_rows_received = kernel_rows_received_counter[5]; //==32
assign image_rows_received = image_words_received_counter[8:3]; // words / 8 bc each image row is 8 dram words 
assign pooled_rows_finished = pooled_rows_finished_counter; 
assign staging_half_full  = staging_half_full_register; 
endmodule 



//============================================ computer_sequencer ===============================================================
// Steps the compute datapath through the 15 pooled rows of one image.
// For each pooled row r it loads the 5x5 window (PRIME), then runs 15 tiles
// (one tile = one output column c) with the 8 kernels k in the innermost loop.
//
//  STATE MACHINE
//  -------------
//    WAIT_FOR_ROW  --(row r ready)-->  PRIME  --(prime_counter == 11)-->  TILE
//    TILE  --(c == 14 and k == 7)-->  ROW_DONE
//    ROW_DONE  --(r == 14)-->  COMPUTE_DONE,  otherwise  -->  WAIT_FOR_ROW
//    COMPUTE_DONE  --(run_start_pulse)-->  WAIT_FOR_ROW  (r = 0)
//
//    "row r ready" =   all_kernel_rows_received           (all 32 kernel rows)
//                  and image_rows_received >= min(2r + 5, 32)
//                      (image rows 2r ... 2r + 4 are in image_row_buffer)
//                  and staging_half_full[r[0]] == 0
//                      (output_staging_buffer half for row r is free)
//
//  DATAPATH LATENCIES THIS MODULE IS TIMED AGAINST (control driven in cycle X)
//  ---------------------------------------------------------------------------
//    image_row_buffer read  : address in X  -> read data visible in X + 2
//    image_column_window    : enable in X   -> new patch visible in X + 1
//    kernel_storage         : index in X    -> kernel_weight_bus in X + 1
//    convolution_array      : patch, weights and pipeline_tag in the same
//                             cycle (stage S0); output_pixel_tag 4 cycles later
//
//  PRIME (12 cycles, prime_counter i = 0 ... 11) for pooled row r
//  --------------------------------------------------------------
//    read   i = 0 ... 9  : image row 2r + i/2, word i mod 2
//    load   i = 2 ... 11 : the word read in cycle i - 2 lands in window row
//                          j = i/2 - 1; i even -> low half (word 0, columns
//                          0-3), i odd -> high half (word 1, columns 4-7)
//    i = 11              : kernel index 0, so kernel 0 is ready for tile 0
//
//  TILE (cycle k = 0 ... 7 of tile c = 0 ... 14)
//  ---------------------------------------------
//    every cycle      : pipeline_tag = {1, k, c, r}  (patch of tile c and
//                       kernel k are in the S0 registers this cycle)
//                       kernel index = k + 1 (one cycle ahead, wraps 7 -> 0)
//    refill read      : c even, c <= 10, k = 0 ... 4:
//                       image row 2r + k, word c/2 + 2
//    refill load      : c even, c <= 10, k = 2 ... 6:
//                       window_refill_load_enable[k - 2]
//    window move, k=7 : c even, c < 14 -> SHIFT
//                       c odd          -> SHIFT_WITH_REFILL
//                       c = 14         -> none (next row primes from scratch)
//
//  ROW_DONE (1 cycle): pooled_row_done_pulse = 1, r + 1
//
//  Pooled row 14 reads image row 32 for window row 4; the 5-bit row index
//  wraps to slot 0 (image row 24). Those results are masked in
//  post_processing, so the value does not matter.
//
//  All outputs are decoded from the state registers (no extra delay).
module compute_sequencer(
  // Clock and reset
  input wire          clk,
  input wire          reset_n, 
  // From main_phase controller 
  input wire          run_start_pulse, 
  // From control_status_counters  
  input wire          all_kernel_rows_received,
  input wire [5:0]    image_rows_received, 
  input wire [1:0]    staging_half_full, // Path 3, tie to 0 until then
  // To image_row_buffer (read port)
  output logic        image_row_buffer_read_enable,
  output logic [4:0]  window_fill_image_row_index, 
  output logic [2:0]  window_fill_word_index,
  // To image_column_window 
  output logic [1:0]  window_position_source_select,
  output logic [4:0]  window_low_half_enable,
  output logic [4:0]  window_high_half_enable,
  output logic [4:0]  window_refill_load_enable,
  // To kernel_storage 
  output logic [2:0]  kernel_weight_read_kernel_index, 
  // To convolution_array 
  output logic [11:0] pipeline_tag, 
  // To control_status_counters 
  output logic        pooled_row_done_pulse
); 

// Encodings --------------------------------------------------------------------------
// State encoding
localparam logic [2:0] STATE_WAIT_FOR_ROW = 3'd0;
localparam logic [2:0] STATE_PRIME        = 3'd1;
localparam logic [2:0] STATE_TILE         = 3'd2;
localparam logic [2:0] STATE_ROW_DONE     = 3'd3;
localparam logic [2:0] STATE_COMPUTE_DONE = 3'd4;

// window_position_source_select encoding (matches image_column_window)
localparam logic [1:0] WINDOW_SOURCE_SHIFT             = 2'd0;
localparam logic [1:0] WINDOW_SOURCE_SHIFT_WITH_REFILL = 2'd1;
localparam logic [1:0] WINDOW_SOURCE_LOAD              = 2'd2;

// Loop limits
localparam logic [3:0] LAST_PRIME_CYCLE  = 4'd11;
localparam logic [3:0] LAST_TILE_COLUMN  = 4'd14;
localparam logic [2:0] LAST_KERNEL_INDEX = 3'd7;
localparam logic [3:0] LAST_POOLED_ROW   = 4'd14;

// State Registers 
logic [2:0] compute_state;          // STATE_*
logic [3:0] pooled_row_index;       // r: 0 ... 14
logic [3:0] prime_counter;          // i: 0 ... 11 (PRIME only)
logic [3:0] tile_column_index;      // c: 0 ... 14 (TILE only)
logic [2:0] kernel_index;           // k: 0 ... 7  (TILE only)

//==========================================================================
  // Decoded conditions
  //==========================================================================
  //--------------------------------------------------------------------------
  // State decodes
  //--------------------------------------------------------------------------
  logic in_wait_for_row;
  logic in_prime;
  logic in_tile;
  logic in_row_done;

  assign in_wait_for_row = (compute_state == STATE_WAIT_FOR_ROW);
  assign in_prime        = (compute_state == STATE_PRIME);
  assign in_tile         = (compute_state == STATE_TILE);
  assign in_row_done     = (compute_state == STATE_ROW_DONE);

  //--------------------------------------------------------------------------
  // "Row r ready" check (WAIT_FOR_ROW -> PRIME)
  //--------------------------------------------------------------------------
  logic [5:0] first_image_row_of_pooled_row;    // 2r
  logic [5:0] image_rows_needed;                // min(2r + 5, 32)
  logic       image_rows_available;
  logic       staging_half_free;
  logic       pooled_row_ready;

  assign first_image_row_of_pooled_row = {1'b0, pooled_row_index, 1'b0};
  assign image_rows_needed    = (pooled_row_index == LAST_POOLED_ROW) ? 6'd32
                              : (first_image_row_of_pooled_row + 6'd5);
  assign image_rows_available = (image_rows_received >= image_rows_needed);
  assign staging_half_free    = ~staging_half_full[pooled_row_index[0]];
  assign pooled_row_ready     = all_kernel_rows_received && image_rows_available && staging_half_free;

  //--------------------------------------------------------------------------
  // Loop-end conditions
  //--------------------------------------------------------------------------
  logic last_prime_cycle;
  logic last_kernel_of_tile;
  logic last_tile_cycle_of_row;
  logic last_pooled_row;

  assign last_prime_cycle       = (prime_counter == LAST_PRIME_CYCLE);
  assign last_kernel_of_tile    = (kernel_index == LAST_KERNEL_INDEX);
  assign last_tile_cycle_of_row = last_kernel_of_tile && (tile_column_index == LAST_TILE_COLUMN);
  assign last_pooled_row        = (pooled_row_index == LAST_POOLED_ROW);

  //==========================================================================
  // State machine and loop counters
  //==========================================================================
  always_ff @(posedge clk) begin
    if (!reset_n || run_start_pulse) begin
      compute_state     <= STATE_WAIT_FOR_ROW;
      pooled_row_index  <= 4'd0;
      prime_counter     <= 4'd0;
      tile_column_index <= 4'd0;
      kernel_index      <= 3'd0;
    end else begin
      case (compute_state)

        //--- WAIT_FOR_ROW: hold until rows, kernels and staging half are ready
        STATE_WAIT_FOR_ROW: begin
          if (pooled_row_ready) begin
            compute_state <= STATE_PRIME;
            prime_counter <= 4'd0;
          end
        end

        //--- PRIME: 10 reads + 10 window loads over 12 cycles
        STATE_PRIME: begin
          if (last_prime_cycle) begin
            compute_state     <= STATE_TILE;
            tile_column_index <= 4'd0;
            kernel_index      <= 3'd0;
          end else begin
            prime_counter <= prime_counter + 4'd1;
          end
        end

        //--- TILE: k counts every cycle, c counts every 8 cycles
        STATE_TILE: begin
          kernel_index <= kernel_index + 3'd1;                 // 7 wraps to 0
          if (last_tile_cycle_of_row)
            compute_state <= STATE_ROW_DONE;
          else if (last_kernel_of_tile)
            tile_column_index <= tile_column_index + 4'd1;
        end

        //--- ROW_DONE: one cycle; pooled_row_done_pulse is high here
        STATE_ROW_DONE: begin
          if (last_pooled_row) begin
            compute_state <= STATE_COMPUTE_DONE;
          end else begin
            compute_state    <= STATE_WAIT_FOR_ROW;
            pooled_row_index <= pooled_row_index + 4'd1;
          end
        end

        //--- COMPUTE_DONE: all 15 pooled rows issued; wait for the next run
        default: begin
          compute_state <= STATE_COMPUTE_DONE;
        end

      endcase
    end
  end

  //==========================================================================
  // Output decode: PRIME
  //==========================================================================
  //--------------------------------------------------------------------------
  // PRIME reads, cycles i = 0 ... 9: image row 2r + i/2, word i mod 2
  //--------------------------------------------------------------------------
  logic       prime_read_active;
  logic [5:0] prime_read_image_row;
  logic [2:0] prime_read_word;

  assign prime_read_active    = in_prime && (prime_counter <= 4'd9);
  assign prime_read_image_row = first_image_row_of_pooled_row + {3'b000, prime_counter[3:1]};
  assign prime_read_word      = {2'b00, prime_counter[0]};

  //--------------------------------------------------------------------------
  // PRIME loads, cycles i = 2 ... 11: window row j = i/2 - 1,
  // low half when i is even (word 0), high half when i is odd (word 1)
  //--------------------------------------------------------------------------
  logic       prime_load_active;
  logic [2:0] prime_load_window_row;
  logic [4:0] prime_load_window_row_one_hot;
  logic [4:0] prime_low_half_enable;
  logic [4:0] prime_high_half_enable;

  assign prime_load_active             = in_prime && (prime_counter >= 4'd2);
  assign prime_load_window_row         = prime_counter[3:1] - 3'd1;
  assign prime_load_window_row_one_hot = 5'b00001 << prime_load_window_row;
  assign prime_low_half_enable  = (prime_load_active && !prime_counter[0]) ? prime_load_window_row_one_hot : 5'b00000;
  assign prime_high_half_enable = (prime_load_active &&  prime_counter[0]) ? prime_load_window_row_one_hot : 5'b00000;

  //==========================================================================
  // Output decode: TILE
  //==========================================================================
  //--------------------------------------------------------------------------
  // Refill tiles: even tile columns 0, 2, ... 10 fetch word c/2 + 2
  //--------------------------------------------------------------------------
  logic       refill_tile;
  logic       refill_read_active;
  logic [5:0] refill_read_image_row;
  logic [2:0] refill_read_word;

  assign refill_tile           = in_tile && !tile_column_index[0] && (tile_column_index <= 4'd10);
  assign refill_read_active    = refill_tile && (kernel_index <= 3'd4);
  assign refill_read_image_row = first_image_row_of_pooled_row + {3'b000, kernel_index};
  assign refill_read_word      = tile_column_index[3:1] + 3'd2;

  //--------------------------------------------------------------------------
  // Refill loads, k = 2 ... 6: the word read at k - 2 lands in refill
  // register of window row k - 2
  //--------------------------------------------------------------------------
  logic       refill_load_active;
  logic [2:0] refill_load_window_row;
  logic [4:0] refill_load_enable;

  assign refill_load_active     = refill_tile && (kernel_index >= 3'd2) && (kernel_index <= 3'd6);
  assign refill_load_window_row = kernel_index - 3'd2;
  assign refill_load_enable     = refill_load_active ? (5'b00001 << refill_load_window_row) : 5'b00000;

  //--------------------------------------------------------------------------
  // Window move at the last cycle of a tile (k = 7), not after tile 14
  //--------------------------------------------------------------------------
  logic window_shift_active;
  logic window_shift_uses_refill;

  assign window_shift_active      = in_tile && last_kernel_of_tile && (tile_column_index != LAST_TILE_COLUMN);
  assign window_shift_uses_refill = tile_column_index[0];      // odd tile -> SHIFT_WITH_REFILL

  //==========================================================================
  // Outputs
  //==========================================================================
  //--------------------------------------------------------------------------
  // image_row_buffer read port (PRIME reads or TILE refill reads)
  //--------------------------------------------------------------------------
  logic [5:0] selected_read_image_row;

  assign selected_read_image_row      = prime_read_active ? prime_read_image_row : refill_read_image_row;
  assign image_row_buffer_read_enable = prime_read_active || refill_read_active;
  assign window_fill_image_row_index  = selected_read_image_row[4:0];     // row 32 wraps to slot 0
  assign window_fill_word_index       = prime_read_active ? prime_read_word : refill_read_word;

  //--------------------------------------------------------------------------
  // image_column_window controls
  //--------------------------------------------------------------------------
  assign window_position_source_select = in_prime                 ? WINDOW_SOURCE_LOAD
                                       : window_shift_uses_refill ? WINDOW_SOURCE_SHIFT_WITH_REFILL
                                                                  : WINDOW_SOURCE_SHIFT;
  assign window_low_half_enable    = window_shift_active ? 5'b11111 : prime_low_half_enable;
  assign window_high_half_enable   = window_shift_active ? 5'b11111 : prime_high_half_enable;
  assign window_refill_load_enable = refill_load_enable;

  //--------------------------------------------------------------------------
  // kernel_storage select: one cycle ahead of the kernel in use
  //   PRIME : 0 (kernel 0 must be on kernel_weight_bus in tile 0, k = 0)
  //   TILE  : k + 1 (wraps 7 -> 0 for the next tile)
  //--------------------------------------------------------------------------
  assign kernel_weight_read_kernel_index = in_tile ? (kernel_index + 3'd1) : 3'd0;

  //--------------------------------------------------------------------------
  // pipeline_tag = {valid, kernel_index, tile_column_index, pooled_row_index}
  //--------------------------------------------------------------------------
  assign pipeline_tag = {in_tile, kernel_index, tile_column_index, pooled_row_index};

  //--------------------------------------------------------------------------
  // Progress pulse to control_status_counters
  //--------------------------------------------------------------------------
  assign pooled_row_done_pulse = in_row_done;

endmodule
