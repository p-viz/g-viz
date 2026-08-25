use sidera::Sid;

/// Flags for the 6502 processor status register.
pub mod flags {
    pub const CARRY: u8 = 1 << 0;
    pub const ZERO: u8 = 1 << 1;
    pub const INTERRUPT: u8 = 1 << 2;
    pub const DECIMAL: u8 = 1 << 3;
    pub const BREAK: u8 = 1 << 4;
    pub const UNUSED: u8 = 1 << 5;
    pub const OVERFLOW: u8 = 1 << 6;
    pub const NEGATIVE: u8 = 1 << 7;
}

/// A lightweight, cycle-aware MOS 6502 CPU emulator with 64KB C64 address space.
pub struct Cpu6502 {
    pub a: u8,
    pub x: u8,
    pub y: u8,
    pub sp: u8,
    pub pc: u16,
    pub status: u8,
    pub ram: Box<[u8; 65536]>,
    pub cycles: u64,
    pub vic_raster: u8,
    pub cia1_timer_a_latch: u16,
    pub cia1_timer_a_value: u16,
    pub cia1_timer_a_configured: bool,
    pub cia1_timer_a_running: bool,
    pub sid_voice3_waveform: u8,
    pub sid_voice3_envelope: u8,
}

impl Default for Cpu6502 {
    fn default() -> Self {
        Self::new()
    }
}

impl Cpu6502 {
    /// Create a new 6502 CPU with blank 64KB RAM.
    pub fn new() -> Self {
        let mut ram = Box::new([0u8; 65536]);
        // Default C64 processor port DDR and data register ($00 = DDR, $01 = Data)
        ram[0x0000] = 0x2F;
        ram[0x0001] = 0x37; // Standard BASIC/Kernal/IO banking
        Self {
            a: 0,
            x: 0,
            y: 0,
            sp: 0xFF,
            pc: 0,
            status: flags::UNUSED | flags::INTERRUPT,
            ram,
            cycles: 0,
            vic_raster: 0,
            cia1_timer_a_latch: 0,
            cia1_timer_a_value: 0xFFFF,
            cia1_timer_a_configured: false,
            cia1_timer_a_running: false,
            sid_voice3_waveform: 0x55,
            sid_voice3_envelope: 0x00,
        }
    }

    /// Reset CPU registers and stack pointer.
    pub fn reset(&mut self, pc: u16) {
        self.a = 0;
        self.x = 0;
        self.y = 0;
        self.sp = 0xFF;
        self.pc = pc;
        self.status = flags::UNUSED | flags::INTERRUPT;
        self.cycles = 0;
        self.cia1_timer_a_latch = 0;
        self.cia1_timer_a_value = 0xFFFF;
        self.cia1_timer_a_configured = false;
        self.cia1_timer_a_running = false;
        self.ram[0x0000] = 0x2F;
        self.ram[0x0001] = 0x37;
    }

    /// Read byte from 64KB memory map.
    #[inline]
    pub fn read(&mut self, addr: u16) -> u8 {
        match addr {
            // VIC-II rasterline counter emulation
            0xD012 => {
                self.vic_raster = self.vic_raster.wrapping_add(1);
                self.vic_raster
            }
            // SID Voice 3 Waveform / Pseudo-random noise output ($D41B)
            0xD41B | 0xD43B | 0xD45B | 0xD47B => {
                // Advance pseudo-random 8-bit LFSR sequence
                self.sid_voice3_waveform =
                    self.sid_voice3_waveform.wrapping_mul(33).wrapping_add(1);
                self.sid_voice3_waveform
            }
            // SID Voice 3 Envelope output ($D41C)
            0xD41C | 0xD43C | 0xD45C | 0xD47C => self.sid_voice3_envelope,
            // CIA1 Timer A registers
            0xDC04 => (self.cia1_timer_a_value & 0xFF) as u8,
            0xDC05 => ((self.cia1_timer_a_value >> 8) & 0xFF) as u8,
            0xDC0D => 0x00, // No interrupts pending
            0xDC0E => {
                if self.cia1_timer_a_running {
                    0x01
                } else {
                    0x00
                }
            }
            // CIA2 Timer A registers fallback
            0xDD04 => 0xFF,
            0xDD05 => 0x7F,
            _ => self.ram[addr as usize],
        }
    }

    /// Write byte to 64KB memory map and forward SID register writes.
    #[inline]
    pub fn write(&mut self, addr: u16, val: u8, sid: &mut Sid) {
        self.ram[addr as usize] = val;
        // SID registers mirror at 0xD400..=0xD7FF
        if (0xD400..=0xD7FF).contains(&addr) {
            let reg = (addr & 0x1F) as u8;
            sid.write_register(reg, val);
        } else if addr == 0xDC04 {
            // CIA 1 Timer A latch low byte
            self.cia1_timer_a_latch = (self.cia1_timer_a_latch & 0xFF00) | (val as u16);
        } else if addr == 0xDC05 {
            // CIA 1 Timer A latch high byte
            self.cia1_timer_a_latch = (self.cia1_timer_a_latch & 0x00FF) | ((val as u16) << 8);
            self.cia1_timer_a_configured = true;
            self.cia1_timer_a_value = self.cia1_timer_a_latch;
        } else if addr == 0xDC0E {
            // CIA 1 Control Register A
            self.cia1_timer_a_running = (val & 0x01) != 0;
            if (val & 0x10) != 0 {
                self.cia1_timer_a_value = self.cia1_timer_a_latch; // Force reload
            }
        }
    }

    #[inline]
    fn push(&mut self, val: u8, sid: &mut Sid) {
        let addr = 0x0100 | (self.sp as u16);
        self.write(addr, val, sid);
        self.sp = self.sp.wrapping_sub(1);
    }

    #[inline]
    fn pop(&mut self) -> u8 {
        self.sp = self.sp.wrapping_add(1);
        let addr = 0x0100 | (self.sp as u16);
        self.read(addr)
    }

    #[inline]
    fn set_flag(&mut self, flag: u8, val: bool) {
        if val {
            self.status |= flag;
        } else {
            self.status &= !flag;
        }
    }

    #[inline]
    fn get_flag(&self, flag: u8) -> bool {
        (self.status & flag) != 0
    }

    #[inline]
    fn update_nz(&mut self, val: u8) {
        self.set_flag(flags::ZERO, val == 0);
        self.set_flag(flags::NEGATIVE, (val & 0x80) != 0);
    }

    /// Execute a subroutine starting at `addr` until `RTS` or max cycle limit reached.
    pub fn run_subroutine(&mut self, addr: u16, max_cycles: u32, sid: &mut Sid) -> u32 {
        self.pc = addr;
        // Push a return address that lands on 0x0000 with RTS trap
        let initial_sp = self.sp;
        self.push(0xFF, sid);
        self.push(0xFE, sid); // Return address 0xFFFF - 1 = 0xFFFE

        let mut executed_cycles: u32 = 0;
        while executed_cycles < max_cycles {
            // If stack unwinds back to initial_sp, subroutine returned
            if self.sp >= initial_sp || self.pc == 0xFFFF {
                break;
            }

            let c = self.step(sid);
            executed_cycles += c;
            self.cycles += c as u64;
        }

        self.sp = initial_sp;
        executed_cycles
    }

    /// Execute single 6502 instruction. Returns number of cycles consumed.
    pub fn step(&mut self, sid: &mut Sid) -> u32 {
        let opcode = self.read(self.pc);
        self.pc = self.pc.wrapping_add(1);

        match opcode {
            // --- LDA ---
            0xA9 => {
                let v = self.imm();
                self.a = v;
                self.update_nz(self.a);
                2
            }
            0xA5 => {
                let a = self.zp();
                self.a = self.read(a);
                self.update_nz(self.a);
                3
            }
            0xB5 => {
                let a = self.zpx();
                self.a = self.read(a);
                self.update_nz(self.a);
                4
            }
            0xAD => {
                let a = self.abs();
                self.a = self.read(a);
                self.update_nz(self.a);
                4
            }
            0xBD => {
                let a = self.absx();
                self.a = self.read(a);
                self.update_nz(self.a);
                4
            }
            0xB9 => {
                let a = self.absy();
                self.a = self.read(a);
                self.update_nz(self.a);
                4
            }
            0xA1 => {
                let a = self.indx();
                self.a = self.read(a);
                self.update_nz(self.a);
                6
            }
            0xB1 => {
                let a = self.indy();
                self.a = self.read(a);
                self.update_nz(self.a);
                5
            }

            // --- LDX ---
            0xA2 => {
                let v = self.imm();
                self.x = v;
                self.update_nz(self.x);
                2
            }
            0xA6 => {
                let a = self.zp();
                self.x = self.read(a);
                self.update_nz(self.x);
                3
            }
            0xB6 => {
                let a = self.zpy();
                self.x = self.read(a);
                self.update_nz(self.x);
                4
            }
            0xAE => {
                let a = self.abs();
                self.x = self.read(a);
                self.update_nz(self.x);
                4
            }
            0xBE => {
                let a = self.absy();
                self.x = self.read(a);
                self.update_nz(self.x);
                4
            }

            // --- LDY ---
            0xA0 => {
                let v = self.imm();
                self.y = v;
                self.update_nz(self.y);
                2
            }
            0xA4 => {
                let a = self.zp();
                self.y = self.read(a);
                self.update_nz(self.y);
                3
            }
            0xB4 => {
                let a = self.zpx();
                self.y = self.read(a);
                self.update_nz(self.y);
                4
            }
            0xAC => {
                let a = self.abs();
                self.y = self.read(a);
                self.update_nz(self.y);
                4
            }
            0xBC => {
                let a = self.absx();
                self.y = self.read(a);
                self.update_nz(self.y);
                4
            }

            // --- STA ---
            0x85 => {
                let a = self.zp();
                self.write(a, self.a, sid);
                3
            }
            0x95 => {
                let a = self.zpx();
                self.write(a, self.a, sid);
                4
            }
            0x8D => {
                let a = self.abs();
                self.write(a, self.a, sid);
                4
            }
            0x9D => {
                let a = self.absx();
                self.write(a, self.a, sid);
                5
            }
            0x99 => {
                let a = self.absy();
                self.write(a, self.a, sid);
                5
            }
            0x81 => {
                let a = self.indx();
                self.write(a, self.a, sid);
                6
            }
            0x91 => {
                let a = self.indy();
                self.write(a, self.a, sid);
                6
            }

            // --- STX ---
            0x86 => {
                let a = self.zp();
                self.write(a, self.x, sid);
                3
            }
            0x96 => {
                let a = self.zpy();
                self.write(a, self.x, sid);
                4
            }
            0x8E => {
                let a = self.abs();
                self.write(a, self.x, sid);
                4
            }

            // --- STY ---
            0x84 => {
                let a = self.zp();
                self.write(a, self.y, sid);
                3
            }
            0x94 => {
                let a = self.zpx();
                self.write(a, self.y, sid);
                4
            }
            0x8C => {
                let a = self.abs();
                self.write(a, self.y, sid);
                4
            }

            // --- JMP / JSR / RTS / RTI ---
            0x4C => {
                self.pc = self.abs();
                3
            }
            0x6C => {
                let ptr = self.abs();
                let lo = self.read(ptr) as u16;
                // 6502 indirect jump page wrap bug
                let hi_ptr = if (ptr & 0x00FF) == 0x00FF {
                    ptr & 0xFF00
                } else {
                    ptr + 1
                };
                let hi = self.read(hi_ptr) as u16;
                self.pc = (hi << 8) | lo;
                5
            }
            0x20 => {
                let target = self.abs();
                let ret = self.pc.wrapping_sub(1);
                self.push((ret >> 8) as u8, sid);
                self.push((ret & 0xFF) as u8, sid);
                self.pc = target;
                6
            }
            0x60 => {
                let lo = self.pop() as u16;
                let hi = self.pop() as u16;
                self.pc = ((hi << 8) | lo).wrapping_add(1);
                6
            }
            0x40 => {
                self.status = self.pop() | flags::UNUSED;
                let lo = self.pop() as u16;
                let hi = self.pop() as u16;
                self.pc = (hi << 8) | lo;
                6
            }

            // --- Branching ---
            0x10 => self.branch(!self.get_flag(flags::NEGATIVE)), // BPL
            0x30 => self.branch(self.get_flag(flags::NEGATIVE)),  // BMI
            0x50 => self.branch(!self.get_flag(flags::OVERFLOW)), // BVC
            0x70 => self.branch(self.get_flag(flags::OVERFLOW)),  // BVS
            0x90 => self.branch(!self.get_flag(flags::CARRY)),    // BCC
            0xB0 => self.branch(self.get_flag(flags::CARRY)),     // BCS
            0xD0 => self.branch(!self.get_flag(flags::ZERO)),     // BNE
            0xF0 => self.branch(self.get_flag(flags::ZERO)),      // BEQ

            // --- Register transfers ---
            0xAA => {
                self.x = self.a;
                self.update_nz(self.x);
                2
            } // TAX
            0x8A => {
                self.a = self.x;
                self.update_nz(self.a);
                2
            } // TXA
            0xA8 => {
                self.y = self.a;
                self.update_nz(self.y);
                2
            } // TAY
            0x98 => {
                self.a = self.y;
                self.update_nz(self.a);
                2
            } // TYA
            0xBA => {
                self.x = self.sp;
                self.update_nz(self.x);
                2
            } // TSX
            0x9A => {
                self.sp = self.x;
                2
            } // TXS

            // --- Stack pushes/pulls ---
            0x48 => {
                self.push(self.a, sid);
                3
            } // PHA
            0x68 => {
                self.a = self.pop();
                self.update_nz(self.a);
                4
            } // PLA
            0x08 => {
                self.push(self.status | flags::BREAK | flags::UNUSED, sid);
                3
            } // PHP
            0x28 => {
                self.status = self.pop() | flags::UNUSED;
                4
            } // PLP

            // --- ALU operations: ADC ---
            0x69 => {
                let v = self.imm();
                self.adc(v);
                2
            }
            0x65 => {
                let a = self.zp();
                let v = self.read(a);
                self.adc(v);
                3
            }
            0x75 => {
                let a = self.zpx();
                let v = self.read(a);
                self.adc(v);
                4
            }
            0x6D => {
                let a = self.abs();
                let v = self.read(a);
                self.adc(v);
                4
            }
            0x7D => {
                let a = self.absx();
                let v = self.read(a);
                self.adc(v);
                4
            }
            0x79 => {
                let a = self.absy();
                let v = self.read(a);
                self.adc(v);
                4
            }
            0x61 => {
                let a = self.indx();
                let v = self.read(a);
                self.adc(v);
                6
            }
            0x71 => {
                let a = self.indy();
                let v = self.read(a);
                self.adc(v);
                5
            }

            // --- ALU operations: SBC ---
            0xE9 => {
                let v = self.imm();
                self.sbc(v);
                2
            }
            0xE5 => {
                let a = self.zp();
                let v = self.read(a);
                self.sbc(v);
                3
            }
            0xF5 => {
                let a = self.zpx();
                let v = self.read(a);
                self.sbc(v);
                4
            }
            0xED => {
                let a = self.abs();
                let v = self.read(a);
                self.sbc(v);
                4
            }
            0xFD => {
                let a = self.absx();
                let v = self.read(a);
                self.sbc(v);
                4
            }
            0xF9 => {
                let a = self.absy();
                let v = self.read(a);
                self.sbc(v);
                4
            }
            0xE1 => {
                let a = self.indx();
                let v = self.read(a);
                self.sbc(v);
                6
            }
            0xF1 => {
                let a = self.indy();
                let v = self.read(a);
                self.sbc(v);
                5
            }

            // --- Bitwise AND ---
            0x29 => {
                let v = self.imm();
                self.a &= v;
                self.update_nz(self.a);
                2
            }
            0x25 => {
                let a = self.zp();
                self.a &= self.read(a);
                self.update_nz(self.a);
                3
            }
            0x35 => {
                let a = self.zpx();
                self.a &= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x2D => {
                let a = self.abs();
                self.a &= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x3D => {
                let a = self.absx();
                self.a &= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x39 => {
                let a = self.absy();
                self.a &= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x21 => {
                let a = self.indx();
                self.a &= self.read(a);
                self.update_nz(self.a);
                6
            }
            0x31 => {
                let a = self.indy();
                self.a &= self.read(a);
                self.update_nz(self.a);
                5
            }

            // --- Bitwise ORA ---
            0x09 => {
                let v = self.imm();
                self.a |= v;
                self.update_nz(self.a);
                2
            }
            0x05 => {
                let a = self.zp();
                self.a |= self.read(a);
                self.update_nz(self.a);
                3
            }
            0x15 => {
                let a = self.zpx();
                self.a |= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x0D => {
                let a = self.abs();
                self.a |= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x1D => {
                let a = self.absx();
                self.a |= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x19 => {
                let a = self.absy();
                self.a |= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x01 => {
                let a = self.indx();
                self.a |= self.read(a);
                self.update_nz(self.a);
                6
            }
            0x11 => {
                let a = self.indy();
                self.a |= self.read(a);
                self.update_nz(self.a);
                5
            }

            // --- Bitwise EOR ---
            0x49 => {
                let v = self.imm();
                self.a ^= v;
                self.update_nz(self.a);
                2
            }
            0x45 => {
                let a = self.zp();
                self.a ^= self.read(a);
                self.update_nz(self.a);
                3
            }
            0x55 => {
                let a = self.zpx();
                self.a ^= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x4D => {
                let a = self.abs();
                self.a ^= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x5D => {
                let a = self.absx();
                self.a ^= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x59 => {
                let a = self.absy();
                self.a ^= self.read(a);
                self.update_nz(self.a);
                4
            }
            0x41 => {
                let a = self.indx();
                self.a ^= self.read(a);
                self.update_nz(self.a);
                6
            }
            0x51 => {
                let a = self.indy();
                self.a ^= self.read(a);
                self.update_nz(self.a);
                5
            }

            // --- Comparisons: CMP ---
            0xC9 => {
                let v = self.imm();
                self.cmp(self.a, v);
                2
            }
            0xC5 => {
                let a = self.zp();
                let v = self.read(a);
                self.cmp(self.a, v);
                3
            }
            0xD5 => {
                let a = self.zpx();
                let v = self.read(a);
                self.cmp(self.a, v);
                4
            }
            0xCD => {
                let a = self.abs();
                let v = self.read(a);
                self.cmp(self.a, v);
                4
            }
            0xDD => {
                let a = self.absx();
                let v = self.read(a);
                self.cmp(self.a, v);
                4
            }
            0xD9 => {
                let a = self.absy();
                let v = self.read(a);
                self.cmp(self.a, v);
                4
            }
            0xC1 => {
                let a = self.indx();
                let v = self.read(a);
                self.cmp(self.a, v);
                6
            }
            0xD1 => {
                let a = self.indy();
                let v = self.read(a);
                self.cmp(self.a, v);
                5
            }

            // --- Comparisons: CPX ---
            0xE0 => {
                let v = self.imm();
                self.cmp(self.x, v);
                2
            }
            0xE4 => {
                let a = self.zp();
                let v = self.read(a);
                self.cmp(self.x, v);
                3
            }
            0xEC => {
                let a = self.abs();
                let v = self.read(a);
                self.cmp(self.x, v);
                4
            }

            // --- Comparisons: CPY ---
            0xC0 => {
                let v = self.imm();
                self.cmp(self.y, v);
                2
            }
            0xC4 => {
                let a = self.zp();
                let v = self.read(a);
                self.cmp(self.y, v);
                3
            }
            0xCC => {
                let a = self.abs();
                let v = self.read(a);
                self.cmp(self.y, v);
                4
            }

            // --- Increments & Decrements ---
            0xE8 => {
                self.x = self.x.wrapping_add(1);
                self.update_nz(self.x);
                2
            } // INX
            0xCA => {
                self.x = self.x.wrapping_sub(1);
                self.update_nz(self.x);
                2
            } // DEX
            0xC8 => {
                self.y = self.y.wrapping_add(1);
                self.update_nz(self.y);
                2
            } // INY
            0x88 => {
                self.y = self.y.wrapping_sub(1);
                self.update_nz(self.y);
                2
            } // DEY

            0xE6 => {
                let a = self.zp();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.update_nz(v);
                5
            } // INC zp
            0xF6 => {
                let a = self.zpx();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.update_nz(v);
                6
            }
            0xEE => {
                let a = self.abs();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.update_nz(v);
                6
            }
            0xFE => {
                let a = self.absx();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.update_nz(v);
                7
            }

            0xC6 => {
                let a = self.zp();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.update_nz(v);
                5
            } // DEC zp
            0xD6 => {
                let a = self.zpx();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.update_nz(v);
                6
            }
            0xCE => {
                let a = self.abs();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.update_nz(v);
                6
            }
            0xDE => {
                let a = self.absx();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.update_nz(v);
                7
            }

            // --- Shifts: ASL ---
            0x0A => {
                self.a = self.asl_val(self.a);
                2
            }
            0x06 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                5
            }
            0x16 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                6
            }
            0x0E => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                6
            }
            0x1E => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                7
            }

            // --- Shifts: LSR ---
            0x4A => {
                self.a = self.lsr_val(self.a);
                2
            }
            0x46 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                5
            }
            0x56 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                6
            }
            0x4E => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                6
            }
            0x5E => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                7
            }

            // --- Shifts: ROL ---
            0x2A => {
                self.a = self.rol_val(self.a);
                2
            }
            0x26 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                5
            }
            0x36 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                6
            }
            0x2E => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                6
            }
            0x3E => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                7
            }

            // --- Shifts: ROR ---
            0x6A => {
                self.a = self.ror_val(self.a);
                2
            }
            0x66 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                5
            }
            0x76 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                6
            }
            0x6E => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                6
            }
            0x7E => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                7
            }

            // --- Flags: CLC / SEC / CLI / SEI / CLD / SED / CLV ---
            0x18 => {
                self.set_flag(flags::CARRY, false);
                2
            }
            0x38 => {
                self.set_flag(flags::CARRY, true);
                2
            }
            0x58 => {
                self.set_flag(flags::INTERRUPT, false);
                2
            }
            0x78 => {
                self.set_flag(flags::INTERRUPT, true);
                2
            }
            0xD8 => {
                self.set_flag(flags::DECIMAL, false);
                2
            }
            0xF8 => {
                self.set_flag(flags::DECIMAL, true);
                2
            }
            0xB8 => {
                self.set_flag(flags::OVERFLOW, false);
                2
            }

            // --- BIT test ---
            0x24 => {
                let a = self.zp();
                let val = self.read(a);
                self.bit(val);
                3
            }
            0x2C => {
                let a = self.abs();
                let val = self.read(a);
                self.bit(val);
                4
            }

            // --- BRK (Software interrupt / trap) ---
            0x00 => {
                let ret = self.pc.wrapping_add(1);
                self.push((ret >> 8) as u8, sid);
                self.push((ret & 0xFF) as u8, sid);
                self.push(self.status | flags::BREAK | flags::UNUSED, sid);
                self.set_flag(flags::INTERRUPT, true);
                let lo = self.read(0xFFFE) as u16;
                let hi = self.read(0xFFFF) as u16;
                self.pc = (hi << 8) | lo;
                7
            }

            // --- Unofficial: LAX (LDA + LDX) ---
            0xA7 => {
                let a = self.zp();
                let v = self.read(a);
                self.a = v;
                self.x = v;
                self.update_nz(self.a);
                3
            }
            0xB7 => {
                let a = self.zpy();
                let v = self.read(a);
                self.a = v;
                self.x = v;
                self.update_nz(self.a);
                4
            }
            0xAF => {
                let a = self.abs();
                let v = self.read(a);
                self.a = v;
                self.x = v;
                self.update_nz(self.a);
                4
            }
            0xBF => {
                let a = self.absy();
                let v = self.read(a);
                self.a = v;
                self.x = v;
                self.update_nz(self.a);
                4
            }
            0xA3 => {
                let a = self.indx();
                let v = self.read(a);
                self.a = v;
                self.x = v;
                self.update_nz(self.a);
                6
            }
            0xB3 => {
                let a = self.indy();
                let v = self.read(a);
                self.a = v;
                self.x = v;
                self.update_nz(self.a);
                5
            }
            0xAB => {
                let v = self.imm();
                self.a = v;
                self.x = v;
                self.update_nz(self.a);
                2
            }

            // --- Unofficial: SAX (Store A & X) ---
            0x87 => {
                let a = self.zp();
                self.write(a, self.a & self.x, sid);
                3
            }
            0x97 => {
                let a = self.zpy();
                self.write(a, self.a & self.x, sid);
                4
            }
            0x8F => {
                let a = self.abs();
                self.write(a, self.a & self.x, sid);
                4
            }
            0x83 => {
                let a = self.indx();
                self.write(a, self.a & self.x, sid);
                6
            }

            // --- Unofficial: DCP (DEC then CMP) ---
            0xC7 => {
                let a = self.zp();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.cmp(self.a, v);
                5
            }
            0xD7 => {
                let a = self.zpx();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.cmp(self.a, v);
                6
            }
            0xCF => {
                let a = self.abs();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.cmp(self.a, v);
                6
            }
            0xDF => {
                let a = self.absx();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.cmp(self.a, v);
                7
            }
            0xDB => {
                let a = self.absy();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.cmp(self.a, v);
                7
            }
            0xC3 => {
                let a = self.indx();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.cmp(self.a, v);
                8
            }
            0xD3 => {
                let a = self.indy();
                let v = self.read(a).wrapping_sub(1);
                self.write(a, v, sid);
                self.cmp(self.a, v);
                8
            }

            // --- Unofficial: ISC / ISB (INC then SBC) ---
            0xE7 => {
                let a = self.zp();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.sbc(v);
                5
            }
            0xF7 => {
                let a = self.zpx();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.sbc(v);
                6
            }
            0xEF => {
                let a = self.abs();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.sbc(v);
                6
            }
            0xFF => {
                let a = self.absx();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.sbc(v);
                7
            }
            0xFB => {
                let a = self.absy();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.sbc(v);
                7
            }
            0xE3 => {
                let a = self.indx();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.sbc(v);
                8
            }
            0xF3 => {
                let a = self.indy();
                let v = self.read(a).wrapping_add(1);
                self.write(a, v, sid);
                self.sbc(v);
                8
            }

            // --- Unofficial: SLO (ASL then ORA) ---
            0x07 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                self.a |= v;
                self.update_nz(self.a);
                5
            }
            0x17 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                self.a |= v;
                self.update_nz(self.a);
                6
            }
            0x0F => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                self.a |= v;
                self.update_nz(self.a);
                6
            }
            0x1F => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                self.a |= v;
                self.update_nz(self.a);
                7
            }
            0x1B => {
                let a = self.absy();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                self.a |= v;
                self.update_nz(self.a);
                7
            }
            0x03 => {
                let a = self.indx();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                self.a |= v;
                self.update_nz(self.a);
                8
            }
            0x13 => {
                let a = self.indy();
                let val = self.read(a);
                let v = self.asl_val(val);
                self.write(a, v, sid);
                self.a |= v;
                self.update_nz(self.a);
                8
            }

            // --- Unofficial: RLA (ROL then AND) ---
            0x27 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                self.a &= v;
                self.update_nz(self.a);
                5
            }
            0x37 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                self.a &= v;
                self.update_nz(self.a);
                6
            }
            0x2F => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                self.a &= v;
                self.update_nz(self.a);
                6
            }
            0x3F => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                self.a &= v;
                self.update_nz(self.a);
                7
            }
            0x3B => {
                let a = self.absy();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                self.a &= v;
                self.update_nz(self.a);
                7
            }
            0x23 => {
                let a = self.indx();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                self.a &= v;
                self.update_nz(self.a);
                8
            }
            0x33 => {
                let a = self.indy();
                let val = self.read(a);
                let v = self.rol_val(val);
                self.write(a, v, sid);
                self.a &= v;
                self.update_nz(self.a);
                8
            }

            // --- Unofficial: SRE (LSR then EOR) ---
            0x47 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                self.a ^= v;
                self.update_nz(self.a);
                5
            }
            0x57 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                self.a ^= v;
                self.update_nz(self.a);
                6
            }
            0x4F => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                self.a ^= v;
                self.update_nz(self.a);
                6
            }
            0x5F => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                self.a ^= v;
                self.update_nz(self.a);
                7
            }
            0x5B => {
                let a = self.absy();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                self.a ^= v;
                self.update_nz(self.a);
                7
            }
            0x43 => {
                let a = self.indx();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                self.a ^= v;
                self.update_nz(self.a);
                8
            }
            0x53 => {
                let a = self.indy();
                let val = self.read(a);
                let v = self.lsr_val(val);
                self.write(a, v, sid);
                self.a ^= v;
                self.update_nz(self.a);
                8
            }

            // --- Unofficial: RRA (ROR then ADC) ---
            0x67 => {
                let a = self.zp();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                self.adc(v);
                5
            }
            0x77 => {
                let a = self.zpx();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                self.adc(v);
                6
            }
            0x6F => {
                let a = self.abs();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                self.adc(v);
                6
            }
            0x7F => {
                let a = self.absx();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                self.adc(v);
                7
            }
            0x7B => {
                let a = self.absy();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                self.adc(v);
                7
            }
            0x63 => {
                let a = self.indx();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                self.adc(v);
                8
            }
            0x73 => {
                let a = self.indy();
                let val = self.read(a);
                let v = self.ror_val(val);
                self.write(a, v, sid);
                self.adc(v);
                8
            }

            // --- Unofficial: ANC (AND imm, set carry = bit 7) ---
            0x0B | 0x2B => {
                let v = self.imm();
                self.a &= v;
                self.update_nz(self.a);
                self.set_flag(flags::CARRY, (self.a & 0x80) != 0);
                2
            }

            // --- Unofficial: ALR / ASR (AND imm, then LSR A) ---
            0x4B => {
                let v = self.imm();
                self.a &= v;
                self.a = self.lsr_val(self.a);
                2
            }

            // --- Unofficial: ARR (AND imm, then ROR A) ---
            0x6B => {
                let v = self.imm();
                self.a &= v;
                self.a = self.ror_val(self.a);
                2
            }

            // --- Unofficial: SBX / AXS ((A & X) - imm -> X) ---
            0xCB => {
                let v = self.imm();
                let ax = (self.a & self.x) as u16;
                let diff = ax.wrapping_sub(v as u16);
                self.set_flag(flags::CARRY, (self.a & self.x) >= v);
                self.x = diff as u8;
                self.update_nz(self.x);
                2
            }

            // --- NOP and Unofficial multi-byte NOPs (correctly consume operand bytes) ---
            0xEA | 0x1A | 0x3A | 0x5A | 0x7A | 0xDA | 0xFA => 2,

            // 2-byte NOPs (immediate): skip 1 immediate byte
            0x80 | 0x82 | 0x89 | 0xC2 | 0xE2 => {
                let _ = self.imm();
                2
            }

            // 2-byte NOPs (zero-page): read zp
            0x04 | 0x44 | 0x64 => {
                let a = self.zp();
                let _ = self.read(a);
                3
            }
            0x14 | 0x34 | 0x54 | 0x74 | 0xD4 | 0xF4 => {
                let a = self.zpx();
                let _ = self.read(a);
                4
            }

            // 3-byte NOPs (absolute): read abs
            0x0C => {
                let a = self.abs();
                let _ = self.read(a);
                4
            }
            0x1C | 0x3C | 0x5C | 0x7C | 0xDC | 0xFC => {
                let a = self.absx();
                let _ = self.read(a);
                4
            }

            // Default fallback for any remaining opcode
            _ => 2,
        }
    }

    // Addressing mode helpers
    #[inline]
    fn imm(&mut self) -> u8 {
        let v = self.read(self.pc);
        self.pc = self.pc.wrapping_add(1);
        v
    }
    #[inline]
    fn zp(&mut self) -> u16 {
        self.imm() as u16
    }
    #[inline]
    fn zpx(&mut self) -> u16 {
        (self.imm().wrapping_add(self.x)) as u16
    }
    #[inline]
    fn zpy(&mut self) -> u16 {
        (self.imm().wrapping_add(self.y)) as u16
    }
    #[inline]
    fn abs(&mut self) -> u16 {
        let lo = self.imm() as u16;
        let hi = self.imm() as u16;
        (hi << 8) | lo
    }
    #[inline]
    fn absx(&mut self) -> u16 {
        self.abs().wrapping_add(self.x as u16)
    }
    #[inline]
    fn absy(&mut self) -> u16 {
        self.abs().wrapping_add(self.y as u16)
    }
    #[inline]
    fn indx(&mut self) -> u16 {
        let ptr = self.imm().wrapping_add(self.x);
        let lo = self.read(ptr as u16) as u16;
        let hi = self.read(ptr.wrapping_add(1) as u16) as u16;
        (hi << 8) | lo
    }
    #[inline]
    fn indy(&mut self) -> u16 {
        let ptr = self.imm();
        let lo = self.read(ptr as u16) as u16;
        let hi = self.read(ptr.wrapping_add(1) as u16) as u16;
        ((hi << 8) | lo).wrapping_add(self.y as u16)
    }

    #[inline]
    fn branch(&mut self, condition: bool) -> u32 {
        let offset = self.imm() as i8;
        if condition {
            self.pc = self.pc.wrapping_add(offset as u16);
            3
        } else {
            2
        }
    }

    #[inline]
    fn adc(&mut self, val: u8) {
        if self.get_flag(flags::DECIMAL) {
            let c = if self.get_flag(flags::CARRY) { 1 } else { 0 };
            let mut lo = (self.a & 0x0F) + (val & 0x0F) + c;
            let mut hi = (self.a >> 4) + (val >> 4);
            if lo > 9 {
                lo += 6;
                hi += 1;
            }
            let sum_bin = (self.a as u16) + (val as u16) + (c as u16);
            let overflow = (!((self.a ^ val) as u16) & (self.a as u16 ^ sum_bin) & 0x80) != 0;
            self.set_flag(flags::OVERFLOW, overflow);
            if hi > 9 {
                hi += 6;
            }
            self.set_flag(flags::CARRY, hi > 0x0F);
            let res = (hi << 4) | (lo & 0x0F);
            self.a = res;
            self.update_nz(self.a);
        } else {
            let c = if self.get_flag(flags::CARRY) { 1 } else { 0 };
            let sum = self.a as u16 + val as u16 + c;
            let overflow = (!((self.a ^ val) as u16) & (self.a as u16 ^ sum) & 0x80) != 0;
            self.set_flag(flags::CARRY, sum > 0xFF);
            self.set_flag(flags::OVERFLOW, overflow);
            self.a = sum as u8;
            self.update_nz(self.a);
        }
    }

    #[inline]
    fn sbc(&mut self, val: u8) {
        if self.get_flag(flags::DECIMAL) {
            let c = if self.get_flag(flags::CARRY) { 1 } else { 0 };
            let diff_bin = (self.a as u16)
                .wrapping_sub(val as u16)
                .wrapping_sub((1 - c) as u16);
            let overflow = (((self.a ^ val) as u16) & (self.a as u16 ^ diff_bin) & 0x80) != 0;
            self.set_flag(flags::OVERFLOW, overflow);

            let mut lo = (self.a & 0x0F) as i16 - (val & 0x0F) as i16 - (1 - c as i16);
            let mut hi = (self.a >> 4) as i16 - (val >> 4) as i16;
            if lo < 0 {
                lo -= 6;
                hi -= 1;
            }
            if hi < 0 {
                hi -= 6;
            }
            self.set_flag(flags::CARRY, diff_bin <= 0xFF);
            let res = ((hi as u8) << 4) | ((lo as u8) & 0x0F);
            self.a = res;
            self.update_nz(self.a);
        } else {
            self.adc(!val);
        }
    }

    #[inline]
    fn cmp(&mut self, reg: u8, val: u8) {
        let diff = (reg as u16).wrapping_sub(val as u16);
        self.set_flag(flags::CARRY, reg >= val);
        self.update_nz(diff as u8);
    }

    #[inline]
    fn asl_val(&mut self, val: u8) -> u8 {
        self.set_flag(flags::CARRY, (val & 0x80) != 0);
        let res = val << 1;
        self.update_nz(res);
        res
    }

    #[inline]
    fn lsr_val(&mut self, val: u8) -> u8 {
        self.set_flag(flags::CARRY, (val & 0x01) != 0);
        let res = val >> 1;
        self.update_nz(res);
        res
    }

    #[inline]
    fn rol_val(&mut self, val: u8) -> u8 {
        let c = if self.get_flag(flags::CARRY) { 1 } else { 0 };
        self.set_flag(flags::CARRY, (val & 0x80) != 0);
        let res = (val << 1) | c;
        self.update_nz(res);
        res
    }

    #[inline]
    fn ror_val(&mut self, val: u8) -> u8 {
        let c = if self.get_flag(flags::CARRY) { 0x80 } else { 0 };
        self.set_flag(flags::CARRY, (val & 0x01) != 0);
        let res = (val >> 1) | c;
        self.update_nz(res);
        res
    }

    #[inline]
    fn bit(&mut self, val: u8) {
        self.set_flag(flags::ZERO, (self.a & val) == 0);
        self.set_flag(flags::OVERFLOW, (val & 0x40) != 0);
        self.set_flag(flags::NEGATIVE, (val & 0x80) != 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_bcd_decimal_mode() {
        let mut cpu = Cpu6502::new();
        let mut sid = Sid::new(44100);

        // SED (0xF8), LDA #$09 (0xA9, 0x09), ADC #$01 (0x69, 0x01) -> A should be $10
        cpu.ram[0x1000] = 0xF8; // SED
        cpu.ram[0x1001] = 0xA9; // LDA #$09
        cpu.ram[0x1002] = 0x09;
        cpu.ram[0x1003] = 0x69; // ADC #$01
        cpu.ram[0x1004] = 0x01;
        cpu.ram[0x1005] = 0x60; // RTS

        cpu.run_subroutine(0x1000, 100, &mut sid);
        assert_eq!(cpu.a, 0x10, "Decimal mode 9 + 1 should equal BCD 0x10");

        // SBC in decimal mode: $10 - $01 -> $09 (with Carry=1)
        cpu.ram[0x1010] = 0x38; // SEC
        cpu.ram[0x1011] = 0xA9; // LDA #$10
        cpu.ram[0x1012] = 0x10;
        cpu.ram[0x1013] = 0xE9; // SBC #$01
        cpu.ram[0x1014] = 0x01;
        cpu.ram[0x1015] = 0x60; // RTS

        cpu.run_subroutine(0x1010, 100, &mut sid);
        assert_eq!(
            cpu.a, 0x09,
            "Decimal mode 0x10 - 0x01 should equal BCD 0x09"
        );
    }

    #[test]
    fn test_cpu_unofficial_multibyte_nops() {
        let mut cpu = Cpu6502::new();
        let mut sid = Sid::new(44100);

        // 2-byte NOP (0x04 $12) followed by LDA #$42 (0xA9 $42)
        // If 2-byte NOP didn't skip operand $12, $12 would be executed as an opcode!
        cpu.ram[0x1000] = 0x04; // 2-byte NOP (zp)
        cpu.ram[0x1001] = 0x12; // Operand
        cpu.ram[0x1002] = 0xA9; // LDA #$42
        cpu.ram[0x1003] = 0x42;
        cpu.ram[0x1004] = 0x60; // RTS

        cpu.run_subroutine(0x1000, 100, &mut sid);
        assert_eq!(cpu.a, 0x42, "2-byte NOP should correctly skip operand");

        // 3-byte NOP (0x0C $34 $12) followed by LDX #$55
        cpu.ram[0x1010] = 0x0C; // 3-byte NOP (abs)
        cpu.ram[0x1011] = 0x34;
        cpu.ram[0x1012] = 0x12;
        cpu.ram[0x1013] = 0xA2; // LDX #$55
        cpu.ram[0x1014] = 0x55;
        cpu.ram[0x1015] = 0x60; // RTS

        cpu.run_subroutine(0x1010, 100, &mut sid);
        assert_eq!(
            cpu.x, 0x55,
            "3-byte NOP should correctly skip 2 operand bytes"
        );
    }

    #[test]
    fn test_cpu_unofficial_opcodes_lax_sax_dcp() {
        let mut cpu = Cpu6502::new();
        let mut sid = Sid::new(44100);

        cpu.ram[0x0020] = 0x77;

        // LAX zp ($20): loads both A and X with $77
        cpu.ram[0x1000] = 0xA7; // LAX $20
        cpu.ram[0x1001] = 0x20;
        cpu.ram[0x1002] = 0x60; // RTS

        cpu.run_subroutine(0x1000, 100, &mut sid);
        assert_eq!(cpu.a, 0x77);
        assert_eq!(cpu.x, 0x77);

        // SAX zp ($21): stores A & X into $21
        cpu.a = 0x0F;
        cpu.x = 0x17;
        cpu.ram[0x1010] = 0x87; // SAX $21
        cpu.ram[0x1011] = 0x21;
        cpu.ram[0x1012] = 0x60; // RTS

        cpu.run_subroutine(0x1010, 100, &mut sid);
        assert_eq!(cpu.ram[0x0021], 0x0F & 0x17);

        // DCP zp ($20): dec memory then cmp A
        cpu.ram[0x0020] = 0x10;
        cpu.a = 0x0F;
        cpu.ram[0x1020] = 0xC7; // DCP $20
        cpu.ram[0x1021] = 0x20;
        cpu.ram[0x1022] = 0x60; // RTS

        cpu.run_subroutine(0x1020, 100, &mut sid);
        assert_eq!(cpu.ram[0x0020], 0x0F);
        assert!(
            cpu.get_flag(flags::ZERO),
            "DCP should set ZERO flag when A == decremented value"
        );
    }

    #[test]
    fn test_cpu_cia_and_voice3_registers() {
        let mut cpu = Cpu6502::new();
        let mut sid = Sid::new(44100);

        // Voice 3 noise read ($D41B) produces varying non-zero values
        let v1 = cpu.read(0xD41B);
        let v2 = cpu.read(0xD41B);
        assert_ne!(v1, v2, "Voice 3 pseudo-random register should cycle");

        // Write CIA 1 Timer A latch: $DC04 = $52, $DC05 = $4C -> latch = $4C52 (~19538 cycles for 50Hz)
        cpu.write(0xDC04, 0x52, &mut sid);
        cpu.write(0xDC05, 0x4C, &mut sid);
        assert!(cpu.cia1_timer_a_configured);
        assert_eq!(cpu.cia1_timer_a_latch, 0x4C52);
    }
}
